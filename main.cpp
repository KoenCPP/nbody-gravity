// main.cpp — 2-D N-body gravitational simulation with SFML visualisation.
//
// Physics : pairwise Newtonian gravity, Plummer softening, velocity-Verlet
//           integration (symplectic → long-term energy stability).
// Cost    : O(N log N) per step with the Barnes-Hut tree (the default),
//           O(N²) per step with the direct sum (press B to switch).
//           The tree walk is split over all CPU cores (press T to switch).
//
// Compatible with both SFML 2.5+ and SFML 3.x (two small #if blocks below).
//
// Build (Linux/macOS):
//   g++ -std=c++20 -O2 main.cpp -o nbody -lsfml-graphics -lsfml-window -lsfml-system
// Or use the accompanying CMakeLists.txt (works with vcpkg on Windows).
//
// Run:      ./nbody [N] [R]    (default N = 1500, no merging)
//           R is the merge radius: the radius in pixels of a body of mass 1.
//           With R, bodies that touch merge into one body. A larger R makes
//           bodies bigger, so they merge sooner (R = 1 is a good start).
//           Without R, or with R = 0, nothing merges, as before.
// Controls: Space = pause, B = Barnes-Hut / direct sum,
//           T = one thread / all threads, M = merging on / off, Esc = quit.
//           Up / Down arrow = make G 10% larger / smaller (hold to keep going).
//           The window title shows the current G.
// Camera:   mouse wheel = zoom, drag with the left button = pan, R = reset.

#include <SFML/Graphics.hpp>

#include <algorithm>
#include <array>        // std::array (the corner directions in appendDisc)
#include <cassert>      // assert (used in QuadTree::build)
#include <cmath>
#include <concepts>     // std::invocable (QuadTree::forEachBodyNear takes any callable)
#include <cstddef>
#include <cstdint>      // std::uint8_t (used in speedColour; don't rely on SFML to pull it in)
#include <format>       // std::format (the window title with the current G)
#include <iostream>
#include <limits>       // std::numeric_limits (infinity for the bounding box)
#include <numbers>
#include <optional>
#include <random>
#include <span>         // std::span (QuadTree::build takes views, not copies)
#include <string>
#include <thread>       // std::jthread, std::thread::hardware_concurrency
#include <vector>

// ---------------------------------------------------------------------------
// A minimal double-precision 2-D vector.
//
// We do NOT use sf::Vector2f for the physics: float (~7 significant digits)
// accumulates error quickly when millions of force terms are summed each
// second. We simulate in double and convert to float only for drawing.
// Passing by value is deliberate: Vec2 is 16 bytes, cheaper to copy than to
// indirect through a reference.
// ---------------------------------------------------------------------------
struct Vec2 {
    double x = 0.0, y = 0.0;

    constexpr Vec2& operator+=(Vec2 r) { x += r.x; y += r.y; return *this; }
    constexpr Vec2& operator-=(Vec2 r) { x -= r.x; y -= r.y; return *this; }
};

constexpr Vec2 operator+(Vec2 a, Vec2 b) { return a+=b; }
constexpr Vec2 operator-(Vec2 a, Vec2 b) { return a-=b; }
constexpr Vec2 operator*(double s, Vec2 v) { return {s * v.x, s * v.y}; }
constexpr double dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }

// ---------------------------------------------------------------------------
// Simulation configuration.
//
// This lives at namespace scope, NOT nested in Simulation. A nested struct
// cannot be used as a defaulted constructor argument (Config cfg = {}): its
// own default member initializers (G = 400.0, …) are not "available" until the
// enclosing class is complete, and the default argument is parsed before that.
// At namespace scope the type is already complete, so the default works. The
// class aliases it back to Simulation::Config for a familiar name.
//
// Units are "pixels" for length and seconds for time; G is chosen so the
// dynamics look good at this scale (only the product G·M is meaningful).
// ---------------------------------------------------------------------------
struct SimConfig {
    double G           = 400.0;       // gravitational constant
    double softening   = 4.0;         // Plummer softening length ε (pixels)
    double dt          = 1.0 / 120.0; // fixed physics timestep
    double centralMass = 4000.0;      // heavy body at the centre
    double theta       = 0.5;         // Barnes-Hut opening angle: smaller = more exact, slower
    bool   useTree     = true;        // true = Barnes-Hut O(N log N), false = direct sum O(N²)
    unsigned threads   = 0;           // most threads the tree walk may use; 0 = one per CPU core
    bool   merge       = false;       // true = bodies that touch merge into one body
    double mergeRadius = 1.0;         // radius (pixels) of a body of mass 1; mass m has radius mergeRadius·∛m
    bool   trackMergeEnergy = true;   // keep the books for mergeEnergy(); costs O(N) per merge
};

// ---------------------------------------------------------------------------
// Barnes-Hut quadtree
//
// Idea: a group of bodies that is far away pulls almost exactly like ONE body
// with the group's total mass, placed at the group's centre of mass. The tree
// cuts the plane into squares of every size, so such groups are always at
// hand. One body then needs about log N force terms instead of N.
//
// Ownership: all nodes live in one std::vector<Node>. A node stores the INDEX
// of its first child, not a pointer. The 4 children are created together, so
// they are neighbours in the vector:
//
//     nodes_:  [ root | c0 | c1 | c2 | c3 | c1.0 | c1.1 | c1.2 | c1.3 | ... ]
//     index:      0     1    2    3    4     5      6      7      8
//
// push_back may move the whole array to a new place. Pointers and references
// into the old place would then dangle; an index stays valid. The vector is
// the only owner of the nodes, so QuadTree needs no destructor, copy or move
// code of its own (Rule of Zero).
//
// Limits: keep theta below about 0.7 (a body is at most size·√2 away from the
// centre of mass of its own square, so below 1/√2 its own square is never
// "far"). Bodies closer together than root size / 2^40 share one leaf: from
// outside they act as one body, and they do not pull on each other.
// ---------------------------------------------------------------------------
class QuadTree {
public:
    // Marker for "no index": the largest std::size_t, never a real index here.
    static constexpr std::size_t none = static_cast<std::size_t>(-1);

    // Never split deeper than this. It stops endless splitting when two
    // bodies are at (almost) the same position.
    static constexpr int maxDepth = 40;

    struct Node {
        Vec2        centre{};            // middle of this square
        double      half       = 0.0;    // half of the side length
        double      mass       = 0.0;    // total mass of all bodies inside this square
        Vec2        com{};               // centre of mass of those bodies
        std::size_t count      = 0;      // number of bodies inside this square
        std::size_t firstChild = none;   // index of child 0, or `none` if this node is a leaf
        std::size_t body       = none;   // index of the body, only when a leaf holds exactly 1 body

        bool isLeaf() const { return firstChild == none; }   // a leaf has no children
    };

    // Build the tree for these bodies. The tree copies what it needs (totals
    // and indices); it keeps no pointer or span to `pos` or `mass` afterwards.
    void build(std::span<const Vec2> pos, std::span<const double> mass) {
        assert(pos.size() == mass.size());   // one mass per position
        nodes_.clear();                      // empty the tree; the vector keeps its memory

        // Step 1: the smallest square that contains all bodies.
        const double inf = std::numeric_limits<double>::infinity();
        Vec2 lo{+inf, +inf};                 // will become the lower-left corner
        Vec2 hi{-inf, -inf};                 // will become the upper-right corner
        for (Vec2 p : pos) {                 // look at every body
            lo.x = std::min(lo.x, p.x);      // smallest x so far
            lo.y = std::min(lo.y, p.y);      // smallest y so far
            hi.x = std::max(hi.x, p.x);      // largest x so far
            hi.y = std::max(hi.y, p.y);      // largest y so far
        }
        Vec2   centre{};                     // middle of the root square (used if there are no bodies)
        double half = 1.0;                   // half side of the root square (used if all bodies coincide)
        if (!pos.empty()) {
            centre = 0.5 * (lo + hi);                                   // middle of the bounding box
            const double widest = std::max(hi.x - lo.x, hi.y - lo.y);   // longest side of the box
            if (widest > 0.0) half = 0.5 * widest * 1.0001;             // tiny margin: border bodies fit
        }
        nodes_.push_back(Node{.centre = centre, .half = half});         // node 0 is the root

        // Step 2: put the bodies in, one by one.
        for (std::size_t i = 0; i < pos.size(); ++i) insert(i, pos, mass);

        // Step 3: until now `com` held the sum of (mass · position). Divide by the mass.
        for (Node& node : nodes_)
            if (node.mass > 0.0) node.com = (1.0 / node.mass) * node.com;
    }

    // Acceleration at point `p`. Pass the index `i` of the body that sits at
    // `p`, so it does not pull on itself. Pass `none` for a point that is not a body.
    Vec2 acceleration(std::size_t i, Vec2 p, const SimConfig& cfg) const {
        Vec2 sum{};                                             // Σ m·d / (|d|² + ε²)^{3/2}
        addPull(0, i, p, cfg.theta * cfg.theta,                 // start the walk at the root (node 0)
                cfg.softening * cfg.softening, sum);
        return cfg.G * sum;                                     // G is the same for every term: multiply once
    }

    // Call visit(j) for every body j that MAY lie within `radius` of point p.
    // The tree only compares squares, so it reports a few bodies too many;
    // the caller checks the real distance. `Visit` is any callable that takes
    // a body index, for example a lambda. (Bodies in a shared leaf, see
    // "Limits" above, are not reported.)
    template <std::invocable<std::size_t> Visit>
    void forEachBodyNear(Vec2 p, double radius, Visit&& visit) const {
        visitNear(0, p, radius, visit);                         // start at the root (node 0)
    }

private:
    // The work behind forEachBodyNear, for the bodies inside node `index`.
    template <typename Visit>
    void visitNear(std::size_t index, Vec2 p, double radius, Visit& visit) const {
        const Node& node = nodes_[index];
        if (node.count == 0) return;                            // empty square: nobody here
        const double reach = node.half + radius;                // the square, made `radius` bigger on all sides
        if (std::abs(p.x - node.centre.x) > reach) return;      // p is too far to the left or right
        if (std::abs(p.y - node.centre.y) > reach) return;      // p is too far above or below
        if (node.isLeaf()) {                                    // a leaf that is close enough
            if (node.body != none) visit(node.body);            // report its body
            return;
        }
        for (std::size_t q = 0; q < 4; ++q)                     // otherwise look into the 4 smaller squares
            visitNear(node.firstChild + q, p, radius, visit);
    }

    // Which of the 4 children of `node` contains point p?
    //
    //     +---+---+
    //     | 2 | 3 |     +1 if p is in the right half
    //     +---+---+     +2 if p is in the upper half
    //     | 0 | 1 |
    //     +---+---+
    std::size_t childOf(std::size_t node, Vec2 p) const {
        const Node& n = nodes_[node];
        std::size_t quadrant = 0;                 // start with lower-left
        if (p.x >= n.centre.x) quadrant += 1;     // right half
        if (p.y >= n.centre.y) quadrant += 2;     // upper half
        return n.firstChild + quadrant;           // the 4 children are stored side by side
    }

    // Count one more body (mass m at position p) in this node.
    void addBody(std::size_t node, double m, Vec2 p) {
        nodes_[node].count += 1;       // one more body in this square
        nodes_[node].mass  += m;       // total mass grows
        nodes_[node].com   += m * p;   // running sum of mass · position (divided by mass later)
    }

    // Give `node` four empty children.
    void split(std::size_t node) {
        // Copy what we need BEFORE the push_backs. A reference `const Vec2& c`
        // would dangle as soon as push_back moves the array (undefined behaviour).
        const Vec2   c = nodes_[node].centre;       // copy of the parent's middle
        const double h = nodes_[node].half / 2.0;   // children are half as big
        nodes_[node].firstChild = nodes_.size();    // the next free index becomes child 0
        for (int q = 0; q < 4; ++q) {               // q = quadrant number, see childOf
            const double dx = (q & 1) ? +h : -h;    // right half or left half
            const double dy = (q & 2) ? +h : -h;    // upper half or lower half
            nodes_.push_back(Node{.centre = {c.x + dx, c.y + dy}, .half = h});   // new empty leaf
        }
    }

    // Put body i into the tree.
    void insert(std::size_t i, std::span<const Vec2> pos, std::span<const double> mass) {
        std::size_t node = 0;                        // start at the root
        for (int depth = 0;; ++depth) {              // go down one level per round
            // We write nodes_[node] every time and never keep a `Node&` here,
            // because split() below can move the array.
            if (nodes_[node].isLeaf()) {
                const bool empty = nodes_[node].count == 0;
                if (empty || depth == maxDepth) {            // free leaf, or too deep to split again
                    addBody(node, mass[i], pos[i]);          // the body stays in this leaf
                    nodes_[node].body = empty ? i : none;    // a shared leaf has no single body
                    return;                                  // done
                }
                // The leaf already holds one body. Split it and move that body one level down.
                const std::size_t old = nodes_[node].body;   // the body that was here
                split(node);                                 // node is now an internal node
                nodes_[node].body = none;                    // internal nodes hold no body themselves
                const std::size_t child = childOf(node, pos[old]);   // where the old body belongs
                addBody(child, mass[old], pos[old]);         // count it there
                nodes_[child].body = old;                    // that child is a leaf with one body
            }
            addBody(node, mass[i], pos[i]);      // internal node: body i is somewhere inside
            node = childOf(node, pos[i]);        // continue in the child that contains it
        }
    }

    // Add to `sum` the pull of everything inside node `index` on the point p.
    // theta2 and eps2 are theta² and ε², squared once by the caller.
    void addPull(std::size_t index, std::size_t i, Vec2 p,
                 double theta2, double eps2, Vec2& sum) const {
        const Node& node = nodes_[index];
        if (node.count == 0) return;                // empty square: nothing pulls
        if (i != none && node.body == i) return;    // this leaf is body i itself: no self-pull

        const Vec2   d     = node.com - p;          // from me to the group's centre of mass
        const double dist2 = dot(d, d);             // distance squared
        const double size  = 2.0 * node.half;       // side length of the square
        // "Far away" means size / distance < theta. Squared on both sides, so
        // we need no sqrt and no division: size² < theta² · distance².
        const bool far = size * size < theta2 * dist2;

        // Special case: a leaf at maxDepth that several bodies share. If I am
        // inside it (not further from its centre of mass than its diagonal),
        // those bodies are at my own position for all practical purposes.
        const bool sharedLeaf = node.isLeaf() && node.count > 1;
        if (sharedLeaf && dist2 <= 2.0 * size * size) return;

        if (node.isLeaf() || far) {                 // one body, or a group that is far away
            const double r2 = dist2 + eps2;         // softened distance squared
            sum += (node.mass / (r2 * std::sqrt(r2))) * d;   // treat it as one point mass: m·d / r³
            return;
        }
        for (std::size_t q = 0; q < 4; ++q)         // too close: look at the 4 smaller squares instead
            addPull(node.firstChild + q, i, p, theta2, eps2, sum);
    }

    std::vector<Node> nodes_;   // all nodes; index 0 is the root
};

// ---------------------------------------------------------------------------
// Simulation
//
// Structure-of-arrays layout: the O(N²) force loop touches only positions and
// masses, so keeping them in separate contiguous vectors maximises cache-line
// utilisation. All vectors are allocated once; nothing allocates per frame.
// (The tree's node vector grows during the first steps and then keeps its
// memory, so after that the tree does not allocate either. The one exception:
// with more than one thread, every step starts new threads, and starting a
// thread allocates a little.)
// The class owns all its resources via std::vector → Rule of Zero applies:
// no user-declared destructor/copy/move needed.
//
// Invariant: pos_, vel_, acc_, accOld_ and mass_ always have the same length,
// and index i means the same body in all five. Merging removes bodies, and
// removeBody() is the only place that does it, for all five vectors at once.
// ---------------------------------------------------------------------------
class Simulation {
public:
    using Config = SimConfig;   // familiar name: Simulation::Config still works

    // Config is defaulted, so existing 4-argument callers are unaffected, while
    // a caller who wants different physics can pass, e.g.,
    //   Simulation sim(n, centre, radius, seed, {.G = 800.0, .dt = 1.0/240});
    // cfg_ is listed first in the init list because it is declared first;
    // matching that order silences -Wreorder and guarantees cfg_ is set before
    // the constructor body reads cfg_.centralMass below.
    Simulation(std::size_t n, Vec2 centre, double discRadius, unsigned seed,
               Config cfg = {})
        : cfg_(cfg), pos_(n), vel_(n), acc_(n), accOld_(n), mass_(n)
    {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> angleDist(0.0, 2.0 * std::numbers::pi);
        std::uniform_real_distribution<double> radiusDist(40.0, discRadius);
        std::uniform_real_distribution<double> massDist(0.5, 2.5);
        std::normal_distribution<double>       jitter(0.0, 0.05);

        // Body 0 is a heavy "star"; the rest start on near-circular orbits
        // around it: |v| = sqrt(G·M / r), directed tangentially.
        pos_[0]  = centre;
        vel_[0]  = {};
        mass_[0] = cfg_.centralMass;

        for (std::size_t i = 1; i < n; ++i) {
            const double r     = radiusDist(rng);
            const double theta = angleDist(rng);
            const Vec2   radial{std::cos(theta), std::sin(theta)};
            const Vec2   tangent{-radial.y, radial.x};

            pos_[i]  = centre + r * radial;
            mass_[i] = massDist(rng);

            const double vOrbit =  std::sqrt(cfg_.G * cfg_.centralMass / r);
            vel_[i] = (vOrbit * (1.0 + jitter(rng))) * tangent;
        }

        removeNetMomentum();
        computeAccelerations();  // prime acc_ so the first Verlet step is valid
    }

    // One velocity-Verlet step:
    //   x(t+dt) = x + v·dt + ½·a·dt²
    //   a(t+dt) = forces at new positions
    //   v(t+dt) = v + ½·(a(t) + a(t+dt))·dt
    // Verlet is symplectic: energy oscillates but does not drift, unlike
    // explicit Euler which pumps energy in and ejects everything.
    void step() {
        const double dt = cfg_.dt;
        for (std::size_t i = 0; i < size(); ++i)
            pos_[i] += dt * vel_[i] + (0.5 * dt * dt) * acc_[i];

        std::swap(acc_, accOld_);   // O(1) pointer swap — no allocation
        computeAccelerations();

        for (std::size_t i = 0; i < size(); ++i)
            vel_[i] += (0.5 * dt) * (accOld_[i] + acc_[i]);

        if (cfg_.merge) mergeCollisions();   // optional: bodies that touch become one body
    }

    std::size_t size() const { return pos_.size(); }
    const std::vector<Vec2>& positions()  const { return pos_; }
    const std::vector<Vec2>& velocities() const { return vel_; }
    double dt() const { return cfg_.dt; }

    // Change the gravitational constant while running. acc_ still holds the
    // accelerations for the old G, so it is recomputed at once; the next
    // Verlet step then starts from accelerations that belong to the new G.
    double G() const { return cfg_.G; }
    void setG(double newG) { cfg_.G = newG; computeAccelerations(); }

    // Switch between Barnes-Hut and the direct sum while running.
    // acc_ is recomputed at once, so the next Verlet step starts from
    // accelerations that belong to the chosen method.
    bool usesTree() const { return cfg_.useTree; }
    void setUseTree(bool on) { cfg_.useTree = on; computeAccelerations(); }

    // Merging on or off while running. Off is the original behaviour.
    bool merges() const { return cfg_.merge; }
    void setMerge(bool on) { cfg_.merge = on; }

    // Radius of body i. It is used only to decide when two bodies touch.
    // Bodies are spheres of the same density: mass grows with radius³, so the
    // radius grows with the cube root of the mass.
    double radius(std::size_t i) const { return cfg_.mergeRadius * std::cbrt(mass_[i]); }

    // Energy that all merges so far have added (+) or removed (−). A merge
    // conserves mass and momentum, but not energy. Subtract this from the
    // change in totalEnergy() to see only the error of the integrator.
    // (Stays 0 when cfg.trackMergeEnergy is false.)
    double mergeEnergy() const { return mergeEnergy_; }

    // Limit the number of threads for the tree walk (0 = one per CPU core).
    void setThreads(unsigned most) { cfg_.threads = most; }

    // How many threads the tree walk uses right now. Starting a thread costs
    // time, so every thread must get enough bodies to be worth it: with few
    // bodies this is 1 and no extra thread is started at all.
    std::size_t threadsInUse() const {
        const std::size_t hardware = std::max(1u, std::thread::hardware_concurrency());   // 0 means "unknown"
        const std::size_t allowed  = cfg_.threads > 0 ? cfg_.threads : hardware;          // the user's limit
        const std::size_t useful   = std::max<std::size_t>(1, size() / minBodiesPerThread);   // enough work for this many
        return std::min(allowed, useful);
    }

    // Total energy E = Σ ½m·v² − Σ_{i<j} G·mᵢ·mⱼ/√(r²+ε²).
    // With softening, E is exactly conserved by the continuous dynamics, so
    // watching it tells you how much error the integrator introduces.
    double totalEnergy() const {
        const double eps2 = cfg_.softening * cfg_.softening;
        double e = 0.0;
        for (std::size_t i = 0; i < size(); ++i) {
            e += 0.5 * mass_[i] * dot(vel_[i], vel_[i]);
            for (std::size_t j = i + 1; j < size(); ++j) {
                const Vec2 d = pos_[j] - pos_[i];
                e -= cfg_.G * mass_[i] * mass_[j] / std::sqrt(dot(d, d) + eps2);
            }
        }
        return e;
    }

private:
    // aᵢ = Σⱼ G·mⱼ·(xⱼ−xᵢ) / (|xⱼ−xᵢ|² + ε²)^{3/2}
    //
    // ε ("softening") caps the force at close range. Without it, two point
    // masses that wander arbitrarily close produce arbitrarily large forces;
    // a finite dt then catapults them apart (the discrete system gains
    // energy where the real system would not).
    //
    // Two ways to compute this sum; cfg_.useTree picks one.
    void computeAccelerations() {
        if (cfg_.useTree) computeAccelerationsTree();
        else              computeAccelerationsDirect();
    }

    // Barnes-Hut, O(N log N): build the tree, then every body walks it once.
    //
    // Newton's third law is NOT used here. Body i and body j may group each
    // other differently, so their two pulls are no longer exactly opposite,
    // and the net force Σ mᵢ·aᵢ on the whole system is no longer exactly zero.
    // Left alone, that small error pushes the whole cloud slowly off-screen.
    // The exact net force is zero, so whatever is left is pure tree error: we
    // spread it evenly over all bodies and subtract it. A uniform shift of all
    // accelerations does not change how bodies move relative to each other.
    //
    // Threads: the tree is built by one thread. The walks are then split over
    // several threads, each with its own range of bodies. No lock is needed:
    //   - all threads only READ the tree, pos_ and mass_ (nothing changes them
    //     during the walks), and
    //   - each thread WRITES only acc_[i] of its own bodies and its own
    //     partial_[w].
    // A data race needs two threads that use the same variable while at least
    // one of them writes it. That never happens here.
    void computeAccelerationsTree() {
        tree_.build(pos_, mass_);                              // new tree for the current positions

        const std::size_t workers = threadsInUse();                      // number of threads, this one included
        const std::size_t chunk   = (size() + workers - 1) / workers;    // bodies per thread, rounded up
        partial_.assign(workers, Partial{});                             // one empty result slot per thread
        {
            std::vector<std::jthread> threads;                           // the extra threads
            threads.reserve(workers - 1);                                // this thread is worker 0, so one fewer
            for (std::size_t w = 1; w < workers; ++w)                    // start workers 1, 2, ...
                threads.emplace_back([this, w, chunk] { walkRange(w, w * chunk, (w + 1) * chunk); });
            walkRange(0, 0, chunk);                                      // meanwhile this thread does the first range
        }   // `threads` is destroyed here. A std::jthread destructor waits until
            // its thread has finished, so after this line all walks are done.

        Vec2   netForce{};                                     // Σ mᵢ·aᵢ, should be zero
        double totalMass = 0.0;                                // Σ mᵢ
        for (const Partial& part : partial_) {                 // add up what the threads reported
            netForce  += part.force;
            totalMass += part.mass;
        }
        if (totalMass > 0.0) {                                 // avoid 0/0 for a massless system
            const Vec2 aDrift = (1.0 / totalMass) * netForce;  // the spurious acceleration of the whole cloud
            for (Vec2& a : acc_) a -= aDrift;                  // remove it: total momentum is conserved again
        }
    }

    // The work of one thread: the tree walk for bodies begin .. end-1.
    // The sums are local variables, so only this thread can touch them; the
    // result goes into this thread's own slot with one write at the end.
    void walkRange(std::size_t w, std::size_t begin, std::size_t end) {
        end = std::min(end, size());                           // the last range can be shorter
        Vec2   force{};                                        // Σ mᵢ·aᵢ over this range
        double mass = 0.0;                                     // Σ mᵢ over this range
        for (std::size_t i = begin; i < end; ++i) {            // every body in the range ...
            acc_[i] = tree_.acceleration(i, pos_[i], cfg_);    // ... asks the tree for its pull
            force += mass_[i] * acc_[i];                       // add its force to the range total
            mass  += mass_[i];                                 // add its mass to the range total
        }
        partial_[w] = Partial{force, mass};                    // report back
    }

    // Direct sum, O(N²): exact, and the reference to compare the tree against.
    //
    // Newton's third law halves the work: the j-loop starts at i+1 and each
    // interaction updates both bodies.
    //
    // That is also why this loop is NOT split over threads the same way: round
    // i writes acc_[j] of other bodies, so two threads would write the same
    // element at the same time (a data race).
    void computeAccelerationsDirect() {
        std::fill(acc_.begin(), acc_.end(), Vec2{});
        const double eps2 = cfg_.softening * cfg_.softening;

        for (std::size_t i = 0; i < size(); ++i) {
            for (std::size_t j = i + 1; j < size(); ++j) {
                const Vec2   d   = pos_[j] - pos_[i];
                const double r2  = dot(d, d) + eps2;
                const double inv = cfg_.G / (r2 * std::sqrt(r2)); // G/r³
                acc_[i] += (mass_[j] * inv) * d;
                acc_[j] -= (mass_[i] * inv) * d;
            }
        }
    }

    // ----------------------------------------------------------------- merging
    //
    // Two bodies merge when they touch: distance < radius(i) + radius(j).
    // The new body has their total mass, sits at their centre of mass and
    // moves with their total momentum.
    //
    // Finding the pairs: checking every pair would be O(N²) again, so we ask
    // the tree which bodies are near. Who searches how far? If two bodies
    // touch, their distance is below the sum of the radii, which is at most
    // 2 × the LARGER radius. So every body searches a circle of twice its own
    // radius and only looks at bodies that are not bigger than itself. Each
    // touching pair is then found exactly once, by its bigger body.
    void mergeCollisions() {
        // In tree mode the tree of this step still matches the positions. In
        // direct mode there is no tree yet, so build one for the search.
        if (!cfg_.useTree) tree_.build(pos_, mass_);

        dead_.assign(size(), 0);                                // nobody has been merged away yet
        bool anyMerged = false;
        for (std::size_t i = 0; i < size(); ++i) {
            if (dead_[i]) continue;                             // already part of another body
            const double ri = radius(i);
            tree_.forEachBodyNear(pos_[i], 2.0 * ri, [&](std::size_t j) {
                if (j == i || dead_[i] || dead_[j]) return;     // not itself, and both must still exist
                const double rj = radius(j);
                if (rj > ri || (rj == ri && j < i)) return;     // j is bigger: j finds this pair, not i
                const Vec2   d     = pos_[j] - pos_[i];
                const double reach = ri + rj;                   // they touch below this distance
                if (dot(d, d) >= reach * reach) return;         // too far apart
                mergeInto(std::min(i, j), std::max(i, j));      // the lower index survives, so body 0 stays the star
                anyMerged = true;
            });
        }

        if (anyMerged) {                                        // take the dead bodies out
            // From the back to the front: `i-- > 0` tests i and then lowers it,
            // so the loop runs with i = size()-1, ..., 1, 0.
            for (std::size_t i = size(); i-- > 0;)
                if (dead_[i]) removeBody(i);
        }
    }

    // The part of the total energy that belongs to body b: its kinetic energy,
    // and its potential energy with every living body except b itself and `skip`.
    double energyOf(std::size_t b, std::size_t skip) const {
        const double eps2 = cfg_.softening * cfg_.softening;
        double sum = 0.0;                                           // Σ m / √(r² + ε²) over the other bodies
        for (std::size_t k = 0; k < size(); ++k) {
            if (k == b || k == skip || dead_[k]) continue;          // not itself, not its partner, no dead bodies
            const Vec2 d = pos_[k] - pos_[b];
            sum += mass_[k] / std::sqrt(dot(d, d) + eps2);
        }
        return 0.5 * mass_[b] * dot(vel_[b], vel_[b]) - cfg_.G * mass_[b] * sum;
    }

    // Everything in the total energy that involves body a or body b: each
    // one's own part, plus the potential energy between the two.
    double energyOfPair(std::size_t a, std::size_t b) const {
        const Vec2   gap  = pos_[b] - pos_[a];
        const double eps2 = cfg_.softening * cfg_.softening;
        return energyOf(a, b) + energyOf(b, a)
             - cfg_.G * mass_[a] * mass_[b] / std::sqrt(dot(gap, gap) + eps2);
    }

    // Body `gone` becomes part of body `keep`.
    void mergeInto(std::size_t keep, std::size_t gone) {
        const bool   track  = cfg_.trackMergeEnergy;                // the bookkeeping is optional
        const double before = track ? energyOfPair(keep, gone) : 0.0;   // energy of the two before the merge

        const double m = mass_[keep] + mass_[gone];                 // mass is conserved
        assert(m > 0.0);                                            // we divide by it below
        pos_[keep] = (1.0 / m) * (mass_[keep] * pos_[keep] + mass_[gone] * pos_[gone]);   // centre of mass of the two
        vel_[keep] = (1.0 / m) * (mass_[keep] * vel_[keep] + mass_[gone] * vel_[gone]);   // momentum is conserved
        acc_[keep] = (1.0 / m) * (mass_[keep] * acc_[keep] + mass_[gone] * acc_[gone]);   // total force / total mass
        mass_[keep] = m;
        dead_[gone] = 1;                                            // removed later, by removeBody()

        if (track) mergeEnergy_ += energyOf(keep, gone) - before;   // what this merge did to the total energy
    }

    // Remove element i of a vector in O(1): copy the LAST element into slot i,
    // then drop the last slot ("swap and pop"). v.erase() would keep the order,
    // but it moves every later element one place down: O(N).
    // If i is the last index, the element is copied onto itself; that is harmless.
    template <typename T>
    static void removeUnordered(std::vector<T>& v, std::size_t i) {
        v[i] = v.back();
        v.pop_back();
    }

    // Remove body i from ALL parallel vectors, so they stay in step.
    // The order of the bodies changes: the last body gets index i. That is
    // fine here, because no index has a meaning except 0, and body 0 never dies.
    // mergeCollisions() removes from the back to the front, so the body that
    // fills the hole was already checked and is alive.
    void removeBody(std::size_t i) {
        removeUnordered(pos_, i);
        removeUnordered(vel_, i);
        removeUnordered(acc_, i);
        removeUnordered(accOld_, i);
        removeUnordered(mass_, i);
        removeUnordered(dead_, i);
    }

    // Give the whole system zero net momentum so the cloud doesn't drift
    // off-screen: subtract the mass-weighted mean velocity from every body.
    void removeNetMomentum() {
        Vec2 p{};
        double m = 0.0;
        for (std::size_t i = 0; i < size(); ++i) {
            p += mass_[i] * vel_[i];
            m += mass_[i];
        }
        const Vec2 vDrift = (1.0 / m) * p;
        for (Vec2& v : vel_) v -= vDrift;
    }

    // What one thread reports back after its tree walks.
    struct Partial {
        Vec2   force{};      // Σ mᵢ·aᵢ over the thread's bodies
        double mass = 0.0;   // Σ mᵢ over the thread's bodies
    };

    // A thread must get at least this many bodies. Below it, starting the
    // thread costs more time than it saves.
    static constexpr std::size_t minBodiesPerThread = 512;

    Config cfg_;
    std::vector<Vec2>    pos_, vel_, acc_, accOld_;
    std::vector<double>  mass_;
    QuadTree             tree_;      // rebuilt every step; kept as a member so its memory is reused
    std::vector<Partial> partial_;   // one slot per thread; kept as a member for the same reason
    std::vector<char>    dead_;      // scratch for merging: 1 = merged away. (char, not bool:
                                     // std::vector<bool> packs bits and is not a normal vector)
    double               mergeEnergy_ = 0.0;   // see mergeEnergy()
};

// ---------------------------------------------------------------------------
// Rendering helpers
// ---------------------------------------------------------------------------

// Map speed to a cold→hot colour so orbital structure is visible.
sf::Color speedColour(double speed, double vMax) {
    const double frac = std::clamp(speed / vMax, 0.0, 1.0);   // 0..1 along the ramp
    const auto lerp = [](double a, double b, double u) {
        return static_cast<std::uint8_t>(a + (b - a) * u);
    };
    return {lerp(70, 255, frac), lerp(110, 230, frac), lerp(255, 160, frac)};
}

// Add a filled disc to a vertex array of triangles: 12 thin triangles around
// the centre, like slices of a pie. All discs go into ONE vertex array, so the
// graphics card draws them in one go.
void appendDisc(sf::VertexArray& triangles, sf::Vector2f centre, float radius, sf::Color colour) {
    constexpr int slices = 12;
    // The 13 directions of the slice edges (the last equals the first). `static`:
    // computed once, the first time this function runs, and then kept.
    static const std::array<sf::Vector2f, slices + 1> rim = [] {
        std::array<sf::Vector2f, slices + 1> r{};
        for (int k = 0; k <= slices; ++k) {
            const float angle = 2.f * std::numbers::pi_v<float> * static_cast<float>(k) / static_cast<float>(slices);
            r[static_cast<std::size_t>(k)] = sf::Vector2f{std::cos(angle), std::sin(angle)};
        }
        return r;
    }();
    for (std::size_t k = 0; k < slices; ++k) {                              // one triangle per slice
        triangles.append(sf::Vertex{centre, colour});                       // the middle of the disc
        triangles.append(sf::Vertex{centre + radius * rim[k], colour});     // first corner on the edge
        triangles.append(sf::Vertex{centre + radius * rim[k + 1], colour}); // second corner on the edge
    }
}

int main(int argc, char** argv) {
    const unsigned W = 1200, H = 900;
    std::size_t n = 1500;
    SimConfig cfg;                                        // default settings: no merging
    try {
        if (argc > 1) n = std::max<std::size_t>(2, std::stoul(argv[1]));
        if (argc > 2) {                                   // second argument: the merge radius
            const double r = std::stod(argv[2]);
            if (r > 0.0) {                                // 0 (or less) = start without merging
                cfg.merge       = true;
                cfg.mergeRadius = r;
            }
        }
    }
    catch (const std::exception&) {                       // stoul / stod could not read the text
        std::cerr << "Usage: " << argv[0] << " [particle count] [merge radius]\n";
        return 1;
    }

    // The energy check is an exact O(N²) sum. With the tree it would become
    // the slowest part of the program for large N, so above this size we skip
    // it, and with it the bookkeeping of the energy that merges add or remove.
    const bool reportEnergy = n <= 5000;
    cfg.trackMergeEnergy = reportEnergy;

#if SFML_VERSION_MAJOR >= 3
    sf::RenderWindow window(sf::VideoMode(sf::Vector2u{W, H}), "N-body gravity");
#else
    sf::RenderWindow window(sf::VideoMode(W, H), "N-body gravity");
#endif
    window.setFramerateLimit(120);

    Simulation sim(n, Vec2{W / 2.0, H / 2.0}, 380.0, std::random_device{}(), cfg);

    // Put the current G in the window title, so you see it while you change it.
    const auto showG = [&] { window.setTitle(std::format("N-body gravity   G = {:.4g}", sim.G())); };
    showG();

    // Instead of clearing each frame we draw a translucent black rectangle:
    // old pixels fade gradually, which paints orbit trails for free.
    sf::RectangleShape fade(sf::Vector2f{static_cast<float>(W), static_cast<float>(H)});
    fade.setFillColor(sf::Color(0, 0, 0, 40));

    sf::CircleShape star(6.f);
    star.setOrigin(sf::Vector2f{6.f, 6.f});
    star.setFillColor(sf::Color(255, 220, 120));

    sf::VertexArray points(sf::PrimitiveType::Points);
    sf::VertexArray discs(sf::PrimitiveType::Triangles);   // with merging: bodies big enough to show their size

    // Camera: the part of the world that is shown. sf::View stores a centre and
    // a size in world units; SFML stretches that rectangle over the window.
    // It starts as the whole window, so 1 world unit = 1 pixel, as before.
    const sf::Vector2f windowSize{static_cast<float>(W), static_cast<float>(H)};
    const sf::View     homeView(0.5f * windowSize, windowSize);   // (centre, size)
    sf::View           camera = homeView;        // the view we change with the mouse
    bool               dragging = false;         // true while the left button is held down
    sf::Vector2i       lastMouse{};              // mouse position in pixels at the previous mouse event
    int                wipeFrames = 0;           // > 0: clear the window instead of fading it

    // Zoom in or out, keeping the world point under the mouse under the mouse.
    const auto zoomAt = [&](sf::Vector2i pixel, float wheelDelta) {
        const float factor   = std::pow(0.8f, wheelDelta);        // wheel up: factor < 1 = show less = zoom in
        const float newWidth = camera.getSize().x * factor;       // width of the view after zooming
        if (newWidth < 0.01f * windowSize.x || newWidth > 100.f * windowSize.x) return;   // limit: 100x in or out
        const sf::Vector2f before = window.mapPixelToCoords(pixel, camera);   // world point under the mouse now
        camera.zoom(factor);                                                  // change the size of the view
        const sf::Vector2f after  = window.mapPixelToCoords(pixel, camera);   // world point under the mouse after zooming
        camera.move(before - after);                                          // shift the view so the two match again
        wipeFrames = 2;                                                       // the old trails are in the wrong place now
    };

    // Pan: shift the view so the world follows the mouse from lastMouse to pixel.
    const auto panTo = [&](sf::Vector2i pixel) {
        const sf::Vector2f from = window.mapPixelToCoords(lastMouse, camera);   // world point where the mouse was
        const sf::Vector2f to   = window.mapPixelToCoords(pixel, camera);       // world point where the mouse is now
        camera.move(from - to);                                                  // the view goes the opposite way
        lastMouse  = pixel;                                                      // remember for the next mouse event
        wipeFrames = 2;                                                          // the old trails are in the wrong place now
    };

    // Fixed-timestep loop: physics advances in exact dt increments regardless
    // of how fast frames render, so the simulation is frame-rate independent.
    sf::Clock frameClock, energyClock, stepClock;
    double accumulator = 0.0;
    bool paused = false;

    double e0 = reportEnergy ? sim.totalEnergy() : 0.0;   // reference energy for the drift report
    bool   energyStale = false;                           // true after G changed: e0 must be taken again

    // Multiply G by `factor`. The potential energy is proportional to G, so the
    // total energy jumps when G changes. That jump is not an error of the
    // integrator, so the drift report starts again from zero (at the next report).
    const auto scaleG = [&](double factor) {
        sim.setG(sim.G() * factor);
        showG();
        energyStale = true;
    };

    double stepSeconds = 0.0;   // time spent in sim.step() since the last report
    int    stepCount   = 0;     // number of steps since the last report
    bool   allThreads  = true;  // key T: true = one thread per CPU core, false = one thread

    window.clear(sf::Color::Black);

    while (window.isOpen()) {
#if SFML_VERSION_MAJOR >= 3
        while (const std::optional event = window.pollEvent()) {
            if (event->is<sf::Event::Closed>())
                window.close();
            else if (const auto* key = event->getIf<sf::Event::KeyPressed>()) {
                if (key->code == sf::Keyboard::Key::Space)  paused = !paused;
                if (key->code == sf::Keyboard::Key::B)      sim.setUseTree(!sim.usesTree());
                if (key->code == sf::Keyboard::Key::T)      { allThreads = !allThreads; sim.setThreads(allThreads ? 0 : 1); }
                if (key->code == sf::Keyboard::Key::M)      sim.setMerge(!sim.merges());
                if (key->code == sf::Keyboard::Key::Up)     scaleG(1.1);          // G 10% larger
                if (key->code == sf::Keyboard::Key::Down)   scaleG(1.0 / 1.1);    // and back again
                if (key->code == sf::Keyboard::Key::R)      { camera = homeView; wipeFrames = 2; }
                if (key->code == sf::Keyboard::Key::Escape) window.close();
            }
            else if (const auto* wheel = event->getIf<sf::Event::MouseWheelScrolled>()) {
                if (wheel->wheel == sf::Mouse::Wheel::Vertical) zoomAt(wheel->position, wheel->delta);
            }
            else if (const auto* press = event->getIf<sf::Event::MouseButtonPressed>()) {
                if (press->button == sf::Mouse::Button::Left) { dragging = true; lastMouse = press->position; }
            }
            else if (const auto* release = event->getIf<sf::Event::MouseButtonReleased>()) {
                if (release->button == sf::Mouse::Button::Left) dragging = false;
            }
            else if (const auto* move = event->getIf<sf::Event::MouseMoved>()) {
                if (dragging) panTo(move->position);
            }
        }
#else
        sf::Event event;
        while (window.pollEvent(event)) {
            if (event.type == sf::Event::Closed)
                window.close();
            else if (event.type == sf::Event::KeyPressed) {
                if (event.key.code == sf::Keyboard::Space)  paused = !paused;
                if (event.key.code == sf::Keyboard::B)      sim.setUseTree(!sim.usesTree());
                if (event.key.code == sf::Keyboard::T)      { allThreads = !allThreads; sim.setThreads(allThreads ? 0 : 1); }
                if (event.key.code == sf::Keyboard::M)      sim.setMerge(!sim.merges());
                if (event.key.code == sf::Keyboard::Up)     scaleG(1.1);          // G 10% larger
                if (event.key.code == sf::Keyboard::Down)   scaleG(1.0 / 1.1);    // and back again
                if (event.key.code == sf::Keyboard::R)      { camera = homeView; wipeFrames = 2; }
                if (event.key.code == sf::Keyboard::Escape) window.close();
            }
            else if (event.type == sf::Event::MouseWheelScrolled) {
                if (event.mouseWheelScroll.wheel == sf::Mouse::VerticalWheel)
                    zoomAt({event.mouseWheelScroll.x, event.mouseWheelScroll.y}, event.mouseWheelScroll.delta);
            }
            else if (event.type == sf::Event::MouseButtonPressed) {
                if (event.mouseButton.button == sf::Mouse::Left) {
                    dragging  = true;
                    lastMouse = {event.mouseButton.x, event.mouseButton.y};
                }
            }
            else if (event.type == sf::Event::MouseButtonReleased) {
                if (event.mouseButton.button == sf::Mouse::Left) dragging = false;
            }
            else if (event.type == sf::Event::MouseMoved) {
                if (dragging) panTo({event.mouseMove.x, event.mouseMove.y});
            }
        }
#endif

        // If the button was released outside the window we never got the
        // release event. Ask the mouse itself, so the view does not stay stuck
        // to the cursor.
        if (dragging && !sf::Mouse::isButtonPressed(sf::Mouse::Button::Left)) dragging = false;

        // Clamp so a long stall (window drag, breakpoint) can't queue up
        // thousands of catch-up steps ("spiral of death").
        // The clamp is 4 physics steps: if one step takes longer than dt (large
        // N), the simulation then runs in slow motion with at most 4 steps per
        // frame, instead of freezing the window while it tries to catch up.
        accumulator += std::min(static_cast<double>(frameClock.restart().asSeconds()),
                                4.0 * sim.dt());
        if (!paused) {
            stepClock.restart();                          // start timing the physics
            while (accumulator >= sim.dt()) {
                sim.step();
                accumulator -= sim.dt();
                ++stepCount;
            }
            stepSeconds += stepClock.restart().asSeconds();   // add the time these steps took
        } else {
            accumulator = 0.0;
        }

        // Report relative energy drift once per second. Velocity-Verlet keeps
        // this small (~1e-3) on the minute scale, but it is NOT bounded over
        // long runs: unresolved close encounters at this fixed dt slowly pump
        // energy and can eject bodies, so expect the number to creep up over
        // thousands of seconds. A smaller dt or a larger `softening` reduces it;
        // an adaptive step would help accuracy but break the symplectic property.
        if (energyClock.getElapsedTime().asSeconds() > 1.0f) {
            energyClock.restart();
            if (stepCount > 0) {                          // average time of one physics step
                if (sim.usesTree()) std::cout << "Barnes-Hut, " << sim.threadsInUse() << " thread(s): ";
                else                std::cout << "direct sum: ";
                std::cout << 1000.0 * stepSeconds / stepCount << " ms per step";
                if (reportEnergy) {
                    // Merges change the energy on purpose. Take that part out, so
                    // the number still shows only the error of the integrator.
                    const double e = sim.totalEnergy() - sim.mergeEnergy();
                    if (energyStale) {                    // G was changed since the last report:
                        e0 = e;                           // the energy now is the new reference
                        energyStale = false;
                    }
                    std::cout << ", relative energy drift: " << (e - e0) / std::abs(e0);
                }
                if (sim.size() != n)                      // only once bodies have merged
                    std::cout << ", " << sim.size() << " bodies" << (sim.merges() ? "" : " (merging off)");
                std::cout << '\n';
            }
            stepSeconds = 0.0;                            // start a new measuring period
            stepCount   = 0;
        }

        // The fade rectangle is given in window pixels, so it is drawn with the
        // window's own view. After a camera change the old trails belong to the
        // old view, so we wipe them instead (2 frames: a double-buffered window
        // has two pictures that take turns).
        window.setView(window.getDefaultView());
        if (wipeFrames > 0) {
            window.clear(sf::Color::Black);
            --wipeFrames;
        } else {
            window.draw(fade);
        }

        // Everything below is given in world coordinates: draw it through the camera.
        window.setView(camera);

        // How many world units one screen pixel covers at the current zoom.
        const float worldPerPixel = camera.getSize().x / windowSize.x;

        // Without merging every body is one pixel, as before. With merging a
        // body has a real radius: once that is more than 0.75 pixel on screen,
        // it is drawn as a disc of that size, so you see the bodies grow.
        points.clear();
        discs.clear();
        const bool  showSizes = sim.merges();
        const auto& pos = sim.positions();
        const auto& vel = sim.velocities();
        for (std::size_t i = 1; i < sim.size(); ++i) {
            const sf::Vector2f p{static_cast<float>(pos[i].x),
                                 static_cast<float>(pos[i].y)};
            const sf::Color colour = speedColour(std::sqrt(dot(vel[i], vel[i])), 300.0);
            const float     radius = showSizes ? static_cast<float>(sim.radius(i)) : 0.f;   // world units
            if (radius > 0.75f * worldPerPixel) appendDisc(discs, p, radius, colour);
            else                                points.append(sf::Vertex{p, colour});
        }
        window.draw(points);
        window.draw(discs);

        // A circle is given in world units, so it would grow and shrink with the
        // zoom. Scale it back so the star stays 6 pixels on screen. (The bodies
        // are single points, which are always 1 pixel.)
        //
        // With merging the star has a real size: bodies disappear when they
        // reach its edge, and it grows as it swallows them. Then we draw that
        // real radius instead (but never smaller than 2 pixels on screen).
        const float starRadius = sim.merges()
            ? std::max(static_cast<float>(sim.radius(0)), 2.f * worldPerPixel)
            : 6.f * worldPerPixel;
        star.setScale(sf::Vector2f{starRadius / 6.f, starRadius / 6.f});   // the shape itself has radius 6
        star.setPosition(sf::Vector2f{static_cast<float>(pos[0].x),
                                      static_cast<float>(pos[0].y)});
        window.draw(star);

        window.display();
    }
    return 0;
}
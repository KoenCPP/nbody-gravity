// 2-D N-body gravity with SFML. Barnes-Hut tree or direct sum, velocity-Verlet,
// Plummer softening, optional merging of bodies that touch.
//
// Run:      nbody [N] [R]     N bodies (default 1500), R = merge radius (0 = off)
// Keys:     Space pause, B tree/direct, T all threads/one, M merging, Up/Down G,
//           mouse wheel zoom, left drag pan, R reset camera, Esc quit.
//
// Works with SFML 2.5+ and SFML 3.

#include <SFML/Graphics.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iostream>
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

// Physics runs in double; float only for drawing.
struct Vec2 {
    double x = 0.0, y = 0.0;

    constexpr Vec2& operator+=(Vec2 r) { x += r.x; y += r.y; return *this; }
    constexpr Vec2& operator-=(Vec2 r) { x -= r.x; y -= r.y; return *this; }
};

constexpr Vec2 operator+(Vec2 a, Vec2 b) { return a+=b; }
constexpr Vec2 operator-(Vec2 a, Vec2 b) { return a-=b; }
constexpr Vec2 operator*(double s, Vec2 v) { return {s * v.x, s * v.y}; }
constexpr double dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }

// Lengths in pixels, time in seconds. Only G*M matters for the look.
struct SimConfig {
    double G           = 400.0;
    double softening   = 4.0;         // Plummer softening length
    double dt          = 1.0 / 120.0;
    double centralMass = 4000.0;
    double theta       = 0.5;         // Barnes-Hut opening angle
    bool   useTree     = true;        // false = direct O(N²) sum
    unsigned threads   = 0;           // 0 = one per core
    bool   merge       = false;
    double mergeRadius = 1.0;         // radius of a body of mass 1; mass m -> mergeRadius*cbrt(m)
    bool   trackMergeEnergy = true;
};

// Barnes-Hut quadtree. Nodes live in one vector and refer to children by index,
// since push_back can move the array. The four children are stored together.
class QuadTree {
public:
    static constexpr std::size_t none = static_cast<std::size_t>(-1);
    static constexpr int maxDepth = 40;   // bodies closer than root/2^40 share a leaf

    struct Node {
        Vec2        centre{};
        double      half       = 0.0;
        double      mass       = 0.0;
        Vec2        com{};               // centre of mass (sum of m*p until build() divides)
        std::size_t count      = 0;
        std::size_t firstChild = none;
        std::size_t body       = none;   // set only for a leaf with exactly one body

        bool isLeaf() const { return firstChild == none; }
    };

    void build(std::span<const Vec2> pos, std::span<const double> mass) {
        assert(pos.size() == mass.size());
        nodes_.clear();

        const double inf = std::numeric_limits<double>::infinity();
        Vec2 lo{+inf, +inf};
        Vec2 hi{-inf, -inf};
        for (Vec2 p : pos) {
            lo.x = std::min(lo.x, p.x);
            lo.y = std::min(lo.y, p.y);
            hi.x = std::max(hi.x, p.x);
            hi.y = std::max(hi.y, p.y);
        }
        Vec2   centre{};
        double half = 1.0;
        if (!pos.empty()) {
            centre = 0.5 * (lo + hi);
            const double widest = std::max(hi.x - lo.x, hi.y - lo.y);
            if (widest > 0.0) half = 0.5 * widest * 1.0001;
        }
        nodes_.push_back(Node{.centre = centre, .half = half});

        for (std::size_t i = 0; i < pos.size(); ++i) insert(i, pos, mass);

        for (Node& node : nodes_)
            if (node.mass > 0.0) node.com = (1.0 / node.mass) * node.com;
    }

    // Acceleration at p. i is the body at p (skipped), or `none`.
    Vec2 acceleration(std::size_t i, Vec2 p, const SimConfig& cfg) const {
        Vec2 sum{};
        addPull(0, i, p, cfg.theta * cfg.theta,
                cfg.softening * cfg.softening, sum);
        return cfg.G * sum;
    }

    // Calls visit(j) for every body that may lie within radius of p. Bodies in
    // a shared leaf are not reported.
    template <std::invocable<std::size_t> Visit>
    void forEachBodyNear(Vec2 p, double radius, Visit&& visit) const {
        visitNear(0, p, radius, visit);
    }

private:
    template <typename Visit>
    void visitNear(std::size_t index, Vec2 p, double radius, Visit& visit) const {
        const Node& node = nodes_[index];
        if (node.count == 0) return;
        const double reach = node.half + radius;
        if (std::abs(p.x - node.centre.x) > reach) return;
        if (std::abs(p.y - node.centre.y) > reach) return;
        if (node.isLeaf()) {
            if (node.body != none) visit(node.body);
            return;
        }
        for (std::size_t q = 0; q < 4; ++q)
            visitNear(node.firstChild + q, p, radius, visit);
    }

    // Quadrant bits: +1 right half, +2 upper half.
    std::size_t childOf(std::size_t node, Vec2 p) const {
        const Node& n = nodes_[node];
        std::size_t quadrant = 0;
        if (p.x >= n.centre.x) quadrant += 1;
        if (p.y >= n.centre.y) quadrant += 2;
        return n.firstChild + quadrant;
    }

    void addBody(std::size_t node, double m, Vec2 p) {
        nodes_[node].count += 1;
        nodes_[node].mass  += m;
        nodes_[node].com   += m * p;
    }

    void split(std::size_t node) {
        // Copy before push_back: a reference into nodes_ would dangle.
        const Vec2   c = nodes_[node].centre;
        const double h = nodes_[node].half / 2.0;
        nodes_[node].firstChild = nodes_.size();
        for (int q = 0; q < 4; ++q) {
            const double dx = (q & 1) ? +h : -h;
            const double dy = (q & 2) ? +h : -h;
            nodes_.push_back(Node{.centre = {c.x + dx, c.y + dy}, .half = h});
        }
    }

    void insert(std::size_t i, std::span<const Vec2> pos, std::span<const double> mass) {
        std::size_t node = 0;
        for (int depth = 0;; ++depth) {
            // No Node& here: split() can move the array.
            if (nodes_[node].isLeaf()) {
                const bool empty = nodes_[node].count == 0;
                if (empty || depth == maxDepth) {
                    addBody(node, mass[i], pos[i]);
                    nodes_[node].body = empty ? i : none;
                    return;
                }
                const std::size_t old = nodes_[node].body;
                split(node);
                nodes_[node].body = none;
                const std::size_t child = childOf(node, pos[old]);
                addBody(child, mass[old], pos[old]);
                nodes_[child].body = old;
            }
            addBody(node, mass[i], pos[i]);
            node = childOf(node, pos[i]);
        }
    }

    void addPull(std::size_t index, std::size_t i, Vec2 p,
                 double theta2, double eps2, Vec2& sum) const {
        const Node& node = nodes_[index];
        if (node.count == 0) return;
        if (i != none && node.body == i) return;

        const Vec2   d     = node.com - p;
        const double dist2 = dot(d, d);
        const double size  = 2.0 * node.half;
        const bool far = size * size < theta2 * dist2;   // size/dist < theta, squared

        // A shared leaf at maxDepth that contains p itself: skip.
        const bool sharedLeaf = node.isLeaf() && node.count > 1;
        if (sharedLeaf && dist2 <= 2.0 * size * size) return;

        if (node.isLeaf() || far) {
            const double r2 = dist2 + eps2;
            sum += (node.mass / (r2 * std::sqrt(r2))) * d;
            return;
        }
        for (std::size_t q = 0; q < 4; ++q)
            addPull(node.firstChild + q, i, p, theta2, eps2, sum);
    }

    std::vector<Node> nodes_;
};

// Structure of arrays. pos_, vel_, acc_, accOld_ and mass_ always have the
// same length; removeBody() is the only place that shrinks them.
class Simulation {
public:
    using Config = SimConfig;

    Simulation(std::size_t n, Vec2 centre, double discRadius, unsigned seed,
               Config cfg = {})
        : cfg_(cfg), pos_(n), vel_(n), acc_(n), accOld_(n), mass_(n)
    {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> angleDist(0.0, 2.0 * std::numbers::pi);
        std::uniform_real_distribution<double> radiusDist(40.0, discRadius);
        std::uniform_real_distribution<double> massDist(0.5, 2.5);
        std::normal_distribution<double>       jitter(0.0, 0.05);

        // Body 0 is the star; the rest start on near-circular orbits.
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
        computeAccelerations();
    }

    // Velocity-Verlet.
    void step() {
        const double dt = cfg_.dt;
        for (std::size_t i = 0; i < size(); ++i)
            pos_[i] += dt * vel_[i] + (0.5 * dt * dt) * acc_[i];

        std::swap(acc_, accOld_);
        computeAccelerations();

        for (std::size_t i = 0; i < size(); ++i)
            vel_[i] += (0.5 * dt) * (accOld_[i] + acc_[i]);

        if (cfg_.merge) mergeCollisions();
    }

    std::size_t size() const { return pos_.size(); }
    const std::vector<Vec2>& positions()  const { return pos_; }
    const std::vector<Vec2>& velocities() const { return vel_; }
    double dt() const { return cfg_.dt; }

    // Changing G or the method invalidates acc_, so recompute it at once.
    double G() const { return cfg_.G; }
    void setG(double newG) { cfg_.G = newG; computeAccelerations(); }

    bool usesTree() const { return cfg_.useTree; }
    void setUseTree(bool on) { cfg_.useTree = on; computeAccelerations(); }

    bool merges() const { return cfg_.merge; }
    void setMerge(bool on) { cfg_.merge = on; }

    // Same density for all bodies, so radius ~ cbrt(mass).
    double radius(std::size_t i) const { return cfg_.mergeRadius * std::cbrt(mass_[i]); }

    // Net energy change caused by merges (they conserve momentum, not energy).
    double mergeEnergy() const { return mergeEnergy_; }

    void setThreads(unsigned most) { cfg_.threads = most; }

    std::size_t threadsInUse() const {
        const std::size_t hardware = std::max(1u, std::thread::hardware_concurrency());
        const std::size_t allowed  = cfg_.threads > 0 ? cfg_.threads : hardware;
        const std::size_t useful   = std::max<std::size_t>(1, size() / minBodiesPerThread);
        return std::min(allowed, useful);
    }

    // Exact O(N²) sum; conserved by the softened dynamics, so its drift is integrator error.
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
    void computeAccelerations() {
        if (cfg_.useTree) computeAccelerationsTree();
        else              computeAccelerationsDirect();
    }

    // Build the tree once, then walk it for each body, split over threads.
    // The tree approximation breaks Newton's third law slightly, so the net
    // force on the system is not exactly zero; subtract that drift evenly.
    void computeAccelerationsTree() {
        tree_.build(pos_, mass_);

        const std::size_t workers = threadsInUse();
        const std::size_t chunk   = (size() + workers - 1) / workers;
        partial_.assign(workers, Partial{});
        {
            std::vector<std::jthread> threads;
            threads.reserve(workers - 1);
            for (std::size_t w = 1; w < workers; ++w)
                threads.emplace_back([this, w, chunk] { walkRange(w, w * chunk, (w + 1) * chunk); });
            walkRange(0, 0, chunk);
        }   // jthreads join here

        Vec2   netForce{};
        double totalMass = 0.0;
        for (const Partial& part : partial_) {
            netForce  += part.force;
            totalMass += part.mass;
        }
        if (totalMass > 0.0) {
            const Vec2 aDrift = (1.0 / totalMass) * netForce;
            for (Vec2& a : acc_) a -= aDrift;
        }
    }

    // One thread's share. Only reads the tree, writes its own acc_ range and partial_[w].
    void walkRange(std::size_t w, std::size_t begin, std::size_t end) {
        end = std::min(end, size());
        Vec2   force{};
        double mass = 0.0;
        for (std::size_t i = begin; i < end; ++i) {
            acc_[i] = tree_.acceleration(i, pos_[i], cfg_);
            force += mass_[i] * acc_[i];
            mass  += mass_[i];
        }
        partial_[w] = Partial{force, mass};
    }

    // Direct sum with Newton's third law. Not threaded: round i writes acc_[j].
    void computeAccelerationsDirect() {
        std::fill(acc_.begin(), acc_.end(), Vec2{});
        const double eps2 = cfg_.softening * cfg_.softening;

        for (std::size_t i = 0; i < size(); ++i) {
            for (std::size_t j = i + 1; j < size(); ++j) {
                const Vec2   d   = pos_[j] - pos_[i];
                const double r2  = dot(d, d) + eps2;
                const double inv = cfg_.G / (r2 * std::sqrt(r2));
                acc_[i] += (mass_[j] * inv) * d;
                acc_[j] -= (mass_[i] * inv) * d;
            }
        }
    }

    // Bodies that touch merge. Each body searches a circle of twice its radius
    // and only considers bodies no bigger than itself, so a pair is found once.
    void mergeCollisions() {
        if (!cfg_.useTree) tree_.build(pos_, mass_);   // direct mode has no tree yet

        dead_.assign(size(), 0);
        bool anyMerged = false;
        for (std::size_t i = 0; i < size(); ++i) {
            if (dead_[i]) continue;
            const double ri = radius(i);
            tree_.forEachBodyNear(pos_[i], 2.0 * ri, [&](std::size_t j) {
                if (j == i || dead_[i] || dead_[j]) return;
                const double rj = radius(j);
                if (rj > ri || (rj == ri && j < i)) return;
                const Vec2   d     = pos_[j] - pos_[i];
                const double reach = ri + rj;
                if (dot(d, d) >= reach * reach) return;
                mergeInto(std::min(i, j), std::max(i, j));   // lower index survives; body 0 stays the star
                anyMerged = true;
            });
        }

        if (anyMerged) {
            for (std::size_t i = size(); i-- > 0;)
                if (dead_[i]) removeBody(i);
        }
    }

    // Kinetic energy of b plus its potential energy with every living body except skip.
    double energyOf(std::size_t b, std::size_t skip) const {
        const double eps2 = cfg_.softening * cfg_.softening;
        double sum = 0.0;
        for (std::size_t k = 0; k < size(); ++k) {
            if (k == b || k == skip || dead_[k]) continue;
            const Vec2 d = pos_[k] - pos_[b];
            sum += mass_[k] / std::sqrt(dot(d, d) + eps2);
        }
        return 0.5 * mass_[b] * dot(vel_[b], vel_[b]) - cfg_.G * mass_[b] * sum;
    }

    double energyOfPair(std::size_t a, std::size_t b) const {
        const Vec2   gap  = pos_[b] - pos_[a];
        const double eps2 = cfg_.softening * cfg_.softening;
        return energyOf(a, b) + energyOf(b, a)
             - cfg_.G * mass_[a] * mass_[b] / std::sqrt(dot(gap, gap) + eps2);
    }

    void mergeInto(std::size_t keep, std::size_t gone) {
        const bool   track  = cfg_.trackMergeEnergy;
        const double before = track ? energyOfPair(keep, gone) : 0.0;

        const double m = mass_[keep] + mass_[gone];
        assert(m > 0.0);
        pos_[keep] = (1.0 / m) * (mass_[keep] * pos_[keep] + mass_[gone] * pos_[gone]);
        vel_[keep] = (1.0 / m) * (mass_[keep] * vel_[keep] + mass_[gone] * vel_[gone]);
        acc_[keep] = (1.0 / m) * (mass_[keep] * acc_[keep] + mass_[gone] * acc_[gone]);
        mass_[keep] = m;
        dead_[gone] = 1;

        if (track) mergeEnergy_ += energyOf(keep, gone) - before;
    }

    // Swap-and-pop, O(1); order of bodies changes, which is fine (only index 0 matters).
    template <typename T>
    static void removeUnordered(std::vector<T>& v, std::size_t i) {
        v[i] = v.back();
        v.pop_back();
    }

    void removeBody(std::size_t i) {
        removeUnordered(pos_, i);
        removeUnordered(vel_, i);
        removeUnordered(acc_, i);
        removeUnordered(accOld_, i);
        removeUnordered(mass_, i);
        removeUnordered(dead_, i);
    }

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

    struct Partial {
        Vec2   force{};      // sum of m*a over the thread's bodies
        double mass = 0.0;
    };

    static constexpr std::size_t minBodiesPerThread = 512;

    Config cfg_;
    std::vector<Vec2>    pos_, vel_, acc_, accOld_;
    std::vector<double>  mass_;
    QuadTree             tree_;      // member so its memory is reused each step
    std::vector<Partial> partial_;
    std::vector<char>    dead_;      // 1 = merged away (char: vector<bool> is not a normal vector)
    double               mergeEnergy_ = 0.0;
};

sf::Color speedColour(double speed, double vMax) {
    const double frac = std::clamp(speed / vMax, 0.0, 1.0);
    const auto lerp = [](double a, double b, double u) {
        return static_cast<std::uint8_t>(a + (b - a) * u);
    };
    return {lerp(70, 255, frac), lerp(110, 230, frac), lerp(255, 160, frac)};
}

// A disc as 12 triangles, appended to one shared vertex array.
void appendDisc(sf::VertexArray& triangles, sf::Vector2f centre, float radius, sf::Color colour) {
    constexpr int slices = 12;
    static const std::array<sf::Vector2f, slices + 1> rim = [] {
        std::array<sf::Vector2f, slices + 1> r{};
        for (int k = 0; k <= slices; ++k) {
            const float angle = 2.f * std::numbers::pi_v<float> * static_cast<float>(k) / static_cast<float>(slices);
            r[static_cast<std::size_t>(k)] = sf::Vector2f{std::cos(angle), std::sin(angle)};
        }
        return r;
    }();
    for (std::size_t k = 0; k < slices; ++k) {
        triangles.append(sf::Vertex{centre, colour});
        triangles.append(sf::Vertex{centre + radius * rim[k], colour});
        triangles.append(sf::Vertex{centre + radius * rim[k + 1], colour});
    }
}

int main(int argc, char** argv) {
    const unsigned W = 1200, H = 900;
    std::size_t n = 1500;
    SimConfig cfg;
    try {
        if (argc > 1) n = std::max<std::size_t>(2, std::stoul(argv[1]));
        if (argc > 2) {
            const double r = std::stod(argv[2]);
            if (r > 0.0) {
                cfg.merge       = true;
                cfg.mergeRadius = r;
            }
        }
    }
    catch (const std::exception&) {
        std::cerr << "Usage: " << argv[0] << " [particle count] [merge radius]\n";
        return 1;
    }

    // The energy check is O(N²); skip it for large N.
    const bool reportEnergy = n <= 5000;
    cfg.trackMergeEnergy = reportEnergy;

#if SFML_VERSION_MAJOR >= 3
    sf::RenderWindow window(sf::VideoMode(sf::Vector2u{W, H}), "N-body gravity");
#else
    sf::RenderWindow window(sf::VideoMode(W, H), "N-body gravity");
#endif
    window.setFramerateLimit(120);

    Simulation sim(n, Vec2{W / 2.0, H / 2.0}, 380.0, std::random_device{}(), cfg);

    const auto showG = [&] { window.setTitle(std::format("N-body gravity   G = {:.4g}", sim.G())); };
    showG();

    // Translucent black instead of a clear: old frames fade out as trails.
    sf::RectangleShape fade(sf::Vector2f{static_cast<float>(W), static_cast<float>(H)});
    fade.setFillColor(sf::Color(0, 0, 0, 40));

    sf::CircleShape star(6.f);
    star.setOrigin(sf::Vector2f{6.f, 6.f});
    star.setFillColor(sf::Color(255, 220, 120));

    sf::VertexArray points(sf::PrimitiveType::Points);
    sf::VertexArray discs(sf::PrimitiveType::Triangles);

    // Camera starts as the whole window: 1 world unit = 1 pixel.
    const sf::Vector2f windowSize{static_cast<float>(W), static_cast<float>(H)};
    const sf::View     homeView(0.5f * windowSize, windowSize);
    sf::View           camera = homeView;
    bool               dragging = false;
    sf::Vector2i       lastMouse{};
    int                wipeFrames = 0;           // > 0: clear instead of fade (trails are stale)

    // Zoom about the mouse position.
    const auto zoomAt = [&](sf::Vector2i pixel, float wheelDelta) {
        const float factor   = std::pow(0.8f, wheelDelta);
        const float newWidth = camera.getSize().x * factor;
        if (newWidth < 0.01f * windowSize.x || newWidth > 100.f * windowSize.x) return;
        const sf::Vector2f before = window.mapPixelToCoords(pixel, camera);
        camera.zoom(factor);
        const sf::Vector2f after  = window.mapPixelToCoords(pixel, camera);
        camera.move(before - after);
        wipeFrames = 2;
    };

    const auto panTo = [&](sf::Vector2i pixel) {
        const sf::Vector2f from = window.mapPixelToCoords(lastMouse, camera);
        const sf::Vector2f to   = window.mapPixelToCoords(pixel, camera);
        camera.move(from - to);
        lastMouse  = pixel;
        wipeFrames = 2;
    };

    sf::Clock frameClock, energyClock, stepClock;
    double accumulator = 0.0;
    bool paused = false;

    double e0 = reportEnergy ? sim.totalEnergy() : 0.0;
    bool   energyStale = false;   // G changed: take a new reference energy

    const auto scaleG = [&](double factor) {
        sim.setG(sim.G() * factor);
        showG();
        energyStale = true;
    };

    double stepSeconds = 0.0;
    int    stepCount   = 0;
    bool   allThreads  = true;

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
                if (key->code == sf::Keyboard::Key::Up)     scaleG(1.1);
                if (key->code == sf::Keyboard::Key::Down)   scaleG(1.0 / 1.1);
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
                if (event.key.code == sf::Keyboard::Up)     scaleG(1.1);
                if (event.key.code == sf::Keyboard::Down)   scaleG(1.0 / 1.1);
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

        // A release outside the window never arrives as an event.
        if (dragging && !sf::Mouse::isButtonPressed(sf::Mouse::Button::Left)) dragging = false;

        // Fixed timestep; at most 4 catch-up steps per frame.
        accumulator += std::min(static_cast<double>(frameClock.restart().asSeconds()),
                                4.0 * sim.dt());
        if (!paused) {
            stepClock.restart();
            while (accumulator >= sim.dt()) {
                sim.step();
                accumulator -= sim.dt();
                ++stepCount;
            }
            stepSeconds += stepClock.restart().asSeconds();
        } else {
            accumulator = 0.0;
        }

        // Once a second: step time and energy drift.
        if (energyClock.getElapsedTime().asSeconds() > 1.0f) {
            energyClock.restart();
            if (stepCount > 0) {
                if (sim.usesTree()) std::cout << "Barnes-Hut, " << sim.threadsInUse() << " thread(s): ";
                else                std::cout << "direct sum: ";
                std::cout << 1000.0 * stepSeconds / stepCount << " ms per step";
                if (reportEnergy) {
                    const double e = sim.totalEnergy() - sim.mergeEnergy();
                    if (energyStale) {
                        e0 = e;
                        energyStale = false;
                    }
                    std::cout << ", relative energy drift: " << (e - e0) / std::abs(e0);
                }
                if (sim.size() != n)
                    std::cout << ", " << sim.size() << " bodies" << (sim.merges() ? "" : " (merging off)");
                std::cout << '\n';
            }
            stepSeconds = 0.0;
            stepCount   = 0;
        }

        // Fade in window pixels; wipe for 2 frames (double buffer) after a camera change.
        window.setView(window.getDefaultView());
        if (wipeFrames > 0) {
            window.clear(sf::Color::Black);
            --wipeFrames;
        } else {
            window.draw(fade);
        }

        window.setView(camera);

        const float worldPerPixel = camera.getSize().x / windowSize.x;

        // Points, or discs at the body's radius when merging is on and it is big enough to see.
        points.clear();
        discs.clear();
        const bool  showSizes = sim.merges();
        const auto& pos = sim.positions();
        const auto& vel = sim.velocities();
        for (std::size_t i = 1; i < sim.size(); ++i) {
            const sf::Vector2f p{static_cast<float>(pos[i].x),
                                 static_cast<float>(pos[i].y)};
            const sf::Color colour = speedColour(std::sqrt(dot(vel[i], vel[i])), 300.0);
            const float     radius = showSizes ? static_cast<float>(sim.radius(i)) : 0.f;
            if (radius > 0.75f * worldPerPixel) appendDisc(discs, p, radius, colour);
            else                                points.append(sf::Vertex{p, colour});
        }
        window.draw(points);
        window.draw(discs);

        // Star: fixed 6 px, or its real radius (min 2 px) when merging.
        const float starRadius = sim.merges()
            ? std::max(static_cast<float>(sim.radius(0)), 2.f * worldPerPixel)
            : 6.f * worldPerPixel;
        star.setScale(sf::Vector2f{starRadius / 6.f, starRadius / 6.f});
        star.setPosition(sf::Vector2f{static_cast<float>(pos[0].x),
                                      static_cast<float>(pos[0].y)});
        window.draw(star);

        window.display();
    }
    return 0;
}

// Independent triangle-distance oracle for auditing all stored palm depth labels.
// Build one AABB hierarchy per unscaled mesh, then query every occurrence at any scale.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>
using Point = std::array<double, 3>;
namespace {
Point minus(const Point &a, const Point &b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Point cross(const Point &a, const Point &b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double dot(const Point &a, const Point &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double segment(const Point &p, const Point &origin, const Point &v) {
    const Point t = minus(p, origin);
    const double norm = dot(v, v);
    const double s = norm > 0. ? std::clamp(dot(t, v) / norm, 0., 1.) : 0.;
    const Point d = {t[0] - s * v[0], t[1] - s * v[1], t[2] - s * v[2]};
    return dot(d, d);
}
struct Triangle {
    Point a, b, c, ab, bc, ca, n, mid;
    Triangle(const Point &a, const Point &b, const Point &c)
        : a(a), b(b), c(c), ab(minus(b, a)), bc(minus(c, b)), ca(minus(a, c)), n(cross(ab, bc)) {
        for (int k = 0; k < 3; k++)
            mid[k] = (a[k] + b[k] + c[k]) / 3.;
    }
    double square(const Point &p) const {
        const Point ap = minus(p, a);
        const double n2 = dot(n, n);
        if (n2 > 1e-32 && dot(cross(ab, ap), n) >= 0. && dot(cross(bc, minus(p, b)), n) >= 0. &&
            dot(cross(ca, minus(p, c)), n) >= 0.) {
            double h = dot(ap, n);
            return h * h / n2;
        }
        return std::min({segment(p, a, ab), segment(p, b, bc), segment(p, c, ca)});
    }
};
struct Node {
    int lo, hi, left = -1, right = -1;
    Point mn{1e50, 1e50, 1e50}, mx{-1e50, -1e50, -1e50};
    Node(int a, int b) : lo(a), hi(b) {}
    void include(const Point &p) {
        for (int k = 0; k < 3; k++) {
            mn[k] = std::min(mn[k], p[k]);
            mx[k] = std::max(mx[k], p[k]);
        }
    }
    double bound(const Point &p) const {
        double d = 0;
        for (int k = 0; k < 3; k++) {
            double q = std::max({0., mn[k] - p[k], p[k] - mx[k]});
            d += q * q;
        }
        return d;
    }
};
struct Tree {
    std::vector<Triangle> triangles;
    std::vector<int> order;
    std::vector<Node> nodes;
    int build(int start, int end) {
        int id = int(nodes.size());
        nodes.emplace_back(start, end);
        for (int i = start; i < end; i++) {
            auto &t = triangles[order[i]];
            nodes[id].include(t.a);
            nodes[id].include(t.b);
            nodes[id].include(t.c);
        }
        if (end - start > 8) {
            int mid = (start + end) / 2;
            const auto range = minus(nodes[id].mx, nodes[id].mn);
            int axis = int(std::max_element(range.begin(), range.end()) - range.begin());
            std::nth_element(order.begin() + start, order.begin() + mid, order.begin() + end,
                             [this, axis](int i, int j) {
                                 return triangles[i].mid[axis] < triangles[j].mid[axis];
                             });
            int l = build(start, mid), r = build(mid, end);
            nodes[id].left = l;
            nodes[id].right = r;
        }
        return id;
    }
    void query(int id, const Point &p, double &best) const {
        auto &b = nodes[id];
        if (b.left < 0) {
            for (int i = b.lo; i < b.hi; i++) {
                best = std::min(best, triangles[order[i]].square(p));
            }
            return;
        }
        int l = b.left, r = b.right;
        if (nodes[l].bound(p) > nodes[r].bound(p))
            std::swap(l, r);
        if (nodes[l].bound(p) < best)
            query(l, p, best);
        if (nodes[r].bound(p) < best)
            query(r, p, best);
    }
};
Point coordinate(const double *xyz, int i) { return {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]}; }
} // namespace
extern "C" int nearest(const double *xyz, int nv, const int *ids, int nf, const double *query,
                       int count, double *result) {
    if (nv < 3 || nf < 1 || count < 1)
        return -1;
    Tree h;
    h.order.reserve(nf);
    h.triangles.reserve(nf);
    h.nodes.reserve(nf);
    for (int i = 0; i < nf; i++) {
        const int *r = ids + 3 * i;
        for (int k = 0; k < 3; k++)
            if (r[k] < 0 || r[k] >= nv)
                return -2;
        h.triangles.emplace_back(coordinate(xyz, r[0]), coordinate(xyz, r[1]),
                                 coordinate(xyz, r[2]));
        h.order.push_back(i);
    }
    h.build(0, nf);
    for (int j = 0; j < count; j++) {
        double best = std::numeric_limits<double>::infinity();
        h.query(0, coordinate(query, j), best);
        result[j] = std::sqrt(best);
    }
    return 0;
}

// Measure top-view projected areas independently of all training point samples.
// XY cell centres are (integer + 0.5) * pitch. Each mesh occludes itself only once.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
namespace {
using std::max;
using std::min;
constexpr float missing = -1.e6f;
struct P {
    double x, y, z;
};
struct Surface {
    int x0 = 1 << 26, y0 = 1 << 26, x1 = -(1 << 26), y1 = -(1 << 26);
    int width() const { return x1 - x0 + 1; }
    int height() const { return y1 - y0 + 1; }
    std::vector<float> depth;
    void include(const P &p) {
        x0 = min(x0, int(floor(p.x)));
        y0 = min(y0, int(floor(p.y)));
        x1 = max(x1, int(ceil(p.x)));
        y1 = max(y1, int(ceil(p.y)));
    }
    void fill() { depth.assign(width() * height(), missing); }
    int index(int x, int y) const { return (y - y0) * width() + x - x0; }
    void add(const P &a, const P &b, const P &c) {
        const double x = b.x - a.x, y = b.y - a.y, X = c.x - a.x, Y = c.y - a.y;
        const double d = x * Y - y * X;
        if (std::abs(d) < 1e-10)
            return;
        const double inv = 1. / d;
        const int l = int(ceil(min({a.x, b.x, c.x}))), r = int(floor(max({a.x, b.x, c.x})));
        const int g = int(ceil(min({a.y, b.y, c.y}))), h = int(floor(max({a.y, b.y, c.y})));
        for (int j = g; j <= h; j++) {
            for (int i = l; i <= r; i++) {
                const double u = ((i - a.x) * Y - (j - a.y) * X) * inv;
                const double v = (x * (j - a.y) - y * (i - a.x)) * inv;
                if (u < -1e-10 || v < -1e-10 || u + v > 1 + 1e-10)
                    continue;
                auto &f = depth[index(i, j)];
                f = max(f, float(a.z + u * (b.z - a.z) + v * (c.z - a.z)));
            }
        }
    }
};
} // namespace
extern "C" int coverage(int nv, const double *xyz, int n, const int *boundaries, const int *tri,
                        double pitch, int *out) {
    if (n < 2 || n > 32 || nv < 4 || pitch <= 0)
        return -1;
    std::vector<P> v(nv);
    std::vector<Surface> parts(n);
    Surface global;
    for (int i = 0; i < nv; i++) {
        v[i] = {xyz[3 * i] / pitch - .5, xyz[3 * i + 1] / pitch - .5, xyz[3 * i + 2]};
        if (std::abs(v[i].x) > 8000 || std::abs(v[i].y) > 8000 ||
            !std::isfinite(v[i].x + v[i].y + v[i].z))
            return -2;
        global.include(v[i]);
    }
    if (global.width() > 6000 || global.height() > 6000)
        return -3;
    global.fill();
    std::vector<unsigned char> front(global.depth.size(), 255);
    for (int k = 0; k < n; k++) {
        Surface &s = parts[k];
        if (boundaries[k + 1] <= boundaries[k])
            return -4;
        for (int j = 3 * boundaries[k]; j < 3 * boundaries[k + 1]; j++) {
            const int a = tri[j];
            if (a < 0 || a >= nv)
                return -5;
            s.include(v[a]);
        }
        s.fill();
        for (int j = 3 * boundaries[k]; j < 3 * boundaries[k + 1]; j += 3)
            s.add(v[tri[j]], v[tri[j + 1]], v[tri[j + 2]]);
        for (int y = s.y0; y <= s.y1; y++)
            for (int x = s.x0; x <= s.x1; x++) {
                const float h = s.depth[s.index(x, y)];
                const int i = global.index(x, y);
                if (h > global.depth[i]) {
                    global.depth[i] = h;
                    front[i] = (unsigned char)k;
                }
            }
    }
    std::fill(out, out + n * n, 0);
    for (int k = 1; k < n; k++) {
        auto &s = parts[k];
        for (int y = s.y0; y <= s.y1; y++)
            for (int x = s.x0; x <= s.x1; x++) {
                if (s.depth[s.index(x, y)] == missing)
                    continue;
                int j = front[global.index(x, y)];
                if (j >= n)
                    return -6;
                out[k * n + j]++;
            }
    }
    return 0;
}

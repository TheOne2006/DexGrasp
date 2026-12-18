// Allocation-free batch screening and trajectory execution. Uses the Python wheel's own MuJoCo ABI.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mujoco/mujoco.h>

namespace {
constexpr int HAND = -2, FLOOR = 0, WALL = -1;
constexpr double PI = 3.141592653589793;
using std::max;
using std::min;
enum Status {
    pass,
    bad_state,
    entry_blocked,
    bin_contact,
    neighbor,
    miss,
    slip,
    not_clear,
    double_pick,
    lost,
    hand_target_overlap
};
struct Touch {
    double bin = 0, other = 0, target = 0, self = 0;
    int fingers = 0;
    bool in_bin = false;
};
Touch inspect(const mjModel *m, const mjData *d, const int *cls, int id) {
    Touch z;
    int links[64] = {};
    for (int j = 0; j < d->ncon; j++) {
        auto &c = d->contact[j];
        if (c.dist > 0)
            continue;
        int a = cls[c.geom[0]], b = cls[c.geom[1]];
        if ((a == id && b != HAND && b != id) || (b == id && a != HAND && a != id))
            z.in_bin = true;
        if (a == HAND && b == HAND)
            z.self = max(z.self, -c.dist);
        if ((a == HAND) == (b == HAND))
            continue;
        int other = (a == HAND ? b : a);
        if (other == id) {
            z.target = max(z.target, -c.dist);
            int k = m->geom_bodyid[c.geom[a == HAND ? 0 : 1]];
            if (k < 64 && !links[k] && c.efc_address >= 0) {
                links[k] = 1;
                z.fingers++;
            }
        } else if (other == FLOOR || other == WALL)
            z.bin = max(z.bin, -c.dist);
        else
            z.other = max(z.other, -c.dist);
    }
    return z;
}
void reset(const mjModel *m, mjData *d, const double *objects, const double *hand) {
    mj_resetData(m, d);
    mju_copy(d->qpos, hand, 29);
    mju_copy(d->qpos + 29, objects, m->nq - 29);
    mju_copy(d->ctrl, hand + 7, 22);
    mju_copy3(d->mocap_pos, hand);
    mju_copy4(d->mocap_quat, hand + 3);
    mj_forward(m, d);
}
void relative(const double *hand, const double *obj, double *rel) {
    double r[3], q[4];
    mju_negPose(r, q, hand, hand + 3);
    mju_mulPose(rel, rel + 3, r, q, obj, obj + 3);
}
double deg(const double *a, const double *b) {
    double v = std::abs(mju_dot(a, b, 4));
    return 360. / PI * acos(min(v, 1.));
}
bool bad(const mjModel *m, const mjData *d) {
    for (int i = 0; i < mjNWARNING; i++)
        if (d->warning[i].number)
            return true;
    for (int i = 0; i < m->nq; i++)
        if (!std::isfinite(d->qpos[i]))
            return true;
    return false;
}
// Lowest vertex of the union of collision and visual surfaces in the vertical direction.
double minz(const double *pose, const double *v, int nv) {
    double M[9];
    mju_quat2Mat(M, pose + 3);
    double z = 1e9;
    for (int i = 0; i < nv; i++, v += 3)
        z = min(z, mju_dot3(M + 6, v));
    return z + pose[2];
}
} // namespace
extern "C" int check_version() { return mj_version() == mjVERSION_HEADER && sizeof(mjtNum) == 8; }

// Kinematic checks at entry, three requested frames and intermediate points.
// Own-target contact during closure is left to the dynamic solver.
extern "C" int screen(const mjModel *m, mjData *d, const int *cls, int id, const double *objects,
                      const double *candidates, int n, const double *heights, double *output) {
    if (m->nu != 22 || m->nmocap != 1 || id < 1 || 29 + 7 * id > m->nq)
        return -1;
    mj_resetData(m, d);
    mju_copy(d->qpos + 29, objects, m->nq - 29);
    for (int j = 0; j < n; j++) {
        const double *hand = candidates + 87 * j;
        double *out = output + 4 * j;
        for (int f = 0; f < 9; f++) {
            // Fast rejection at the pregrasp, followed by the remaining sweep.
            if (f <= 2)
                mju_copy(d->qpos, hand + 29 * f, 29);
            else if (f < 7) {
                mju_copy(d->qpos, hand, 29);
                d->qpos[2] += heights[j] * (f - 2) * .25;
            } else {
                const double *a = hand + (f - 7) * 29;
                double sign = mju_dot(a + 3, a + 32, 4) < 0 ? -1 : 1;
                for (int k = 0; k < 29; k++)
                    d->qpos[k] = .5 * (a[k] + a[29 + k] * ((k >= 3 && k < 7) ? sign : 1));
                mju_normalize4(d->qpos + 3);
            }
            mju_copy3(d->mocap_pos, d->qpos);
            mju_copy4(d->mocap_quat, d->qpos + 3);
            mj_fwdPosition(m, d);
            auto t = inspect(m, d, cls, id);
            out[0] = max(out[0], t.bin);
            out[1] = max(out[1], t.other);
            if (f == 0 || (f >= 3 && f < 7))
                out[2] = max(out[2], t.target);
            out[3] = f + 1;
            if (out[0] > .006 || out[1] > .012 || out[2] > .006)
                break;
        }
    }
    return bad(m, d) ? -2 : 0;
}

// Metrics: bin penetration, hand/neighbor penetration, early hand/target penetration,
// relative translation and angle, lift clearance, maximum other motion/angle, final contacts,
// final lift, minimum six-axis clearance, peak post-squeeze target contact depth.
using Feedback = int (*)(int, const double*, double*);

extern "C" int execute_controlled(const mjModel *m, mjData *d, mjData *branch, const int *cls, int id, int body,
                       const double *objects, const double *cmd, int n, int approach, int squeezed,
                       double rim, const double *verts, int nv, double *out, float *trace, int *state,
                       int *axes, int stress_steps, Feedback feedback) {
    const int N = (m->nq - 29) / 7;
    if (id < 1 || id > N || body < 1 || body >= m->nbody || m->nu != 22 || m->nmocap != 1 ||
        n <= squeezed || approach >= squeezed)
        return bad_state;
    reset(m, d, objects, cmd);
    auto record = [&](int i) {
        for (int j = 0; j < m->nq; j++)
            trace[i * m->nq + j] = (float)d->qpos[j];
        *state = i + 1;
    };
    record(0);
    double *object = d->qpos + 29 + 7 * (id - 1);
    const double *initial = objects + 7 * (id - 1);
    auto first = inspect(m, d, cls, id);
    out[12] = first.self;
    if (first.self > .004)
        return 11;
    if (first.bin > 1e-5 || first.other > 1e-5 || first.target > 1e-5)
        return entry_blocked;
    double ref[7] = {};
    int held = 0;
    double endpoint[29];
    for (int frame = 1; frame < n; frame++) {
        const double *x = cmd + frame * 29;
        double corrected[29];
        if (feedback) {
            if (frame <= squeezed) {
                if (feedback(frame - approach, x, corrected)) return bad_state;
                if (frame == squeezed) mju_copy(endpoint, corrected, 29);
            } else {
                // Retain the exact vertical lift relative to the corrected endpoint.
                mju_copy(corrected, endpoint, 29);
                corrected[2] += x[2] - cmd[squeezed * 29 + 2];
            }
            x = corrected;
        }
        mju_copy3(d->mocap_pos, x);
        mju_copy4(d->mocap_quat, x + 3);
        mju_copy(d->ctrl, x + 7, 22);
        for (int sub = 0; sub < 5; sub++) {
            mj_step(m, d);
            auto t = inspect(m, d, cls, id);
            out[0] = max(out[0], t.bin);
            out[1] = max(out[1], t.other);
            if (frame <= approach)
                out[2] = max(out[2], t.target);
            out[11] = max(out[11], t.target);
            out[12] = max(out[12], t.self);
        }
        record(frame);
        if (bad(m, d))
            return bad_state;
        for (int j = 0; j < N; j++)
            if (j != id - 1) {
                const double *p = d->qpos + 29 + 7 * j;
                out[6] = max(out[6], mju_dist3(p, objects + 7 * j));
                out[7] = max(out[7], deg(p + 3, objects + 7 * j + 3));
                if (frame > squeezed && p[2] > max(rim + .025, objects[7 * j + 2] + .070))
                    return double_pick;
            }
        if (out[12] > .004)
            return 11;
        if (out[0] > .003)
            return bin_contact;
        if (out[1] > .005)
            return neighbor;
        if (out[2] > .004)
            return entry_blocked;
        if (out[11] > .009)
            return hand_target_overlap;
        if (frame == squeezed) {
            relative(d->qpos, object, ref);
            if (inspect(m, d, cls, id).fingers == 0)
                return miss;
        }
        if (frame > squeezed) {
            double cur[7];
            relative(d->qpos, object, cur);
            out[3] = max(out[3], mju_dist3(ref, cur));
            out[4] = max(out[4], deg(ref + 3, cur + 3));
            if (out[3] >= .05 || out[4] >= 15.)
                return slip;
            if (frame >= n - 8) {
                auto contact = inspect(m, d, cls, id);
                if (contact.fingers >= 2 && !contact.in_bin)
                    held++;
            }
        }
    }
    mj_forward(m, d);
    auto final = inspect(m, d, cls, id);
    out[5] = minz(object, verts, nv) - rim;
    out[8] = final.fingers;
    out[9] = object[2] - initial[2];
    if (out[5] < .010 || out[9] < .08 || final.in_bin)
        return not_clear;
    if (final.fingers < 2 || held < 6)
        return lost;
    out[10] = out[5];
    for (int axis = 0; axis < 6; axis++) {
        mj_copyData(branch, m, d);
        branch->xfrc_applied[6 * body + axis / 2] = (axis % 2 ? -1. : 1.) * m->body_mass[body] * 9.8;
        const double *p = branch->qpos + 29 + 7 * (id - 1);
        int survived = 0;
        for (int i = 0; i < stress_steps; i += 5) {
            for (int tick = 0; tick < 5; tick++)
                mj_step(m, branch);
            if (bad(m, branch))
                return bad_state;
            double cur[7];
            relative(branch->qpos, p, cur);
            if (mju_dist3(ref, cur) >= .05 || deg(ref + 3, cur + 3) >= 15.)
                break;
            if (i + 5 == stress_steps) {
                mj_forward(m, branch);
                double clear = minz(p, verts, nv) - rim;
                out[10] = min(out[10], clear);
                auto t = inspect(m, branch, cls, id);
                if (t.fingers < 2 || t.in_bin || clear < .010)
                    break;
            }
            survived = i + 5;
        }
        axes[axis] = survived;
    }
    return pass;
}

// Retain the original open-loop ABI for comparisons and historical replays.
extern "C" int execute(const mjModel *m, mjData *d, mjData *branch, const int *cls, int id, int body,
                       const double *objects, const double *cmd, int n, int approach, int squeezed,
                       double rim, const double *verts, int nv, double *out, float *trace, int *state,
                       int *axes, int stress_steps) {
    return execute_controlled(m, d, branch, cls, id, body, objects, cmd, n, approach,
                              squeezed, rim, verts, nv, out, trace, state, axes,
                              stress_steps, nullptr);
}

#include <algorithm>
#include <array>
#include <cmath>
#include <mujoco/mujoco.h>

// Use the measured contact order for both sums and mj_applyFT. The torque
// buffer is scratch only. Do not add the forces to the simulation.
static void hand_background(const mjModel *m, mjData *d, const int *category,
                                const int *groups, double *loads, double *tau) {
    const double zero[3] = {};
    std::fill_n(loads,6,0.);
    std::fill_n(tau,m->nv,0.);
    for (int i=0; i<d->ncon; ++i) {
        const mjContact &c = d->contact[i];
        if (c.efc_address < 0 || c.geom[0]<0 || c.geom[1]<0) continue;
        int a = category[c.geom[0]], b = category[c.geom[1]];
        bool second = a==0 && b==3;
        if (!second && !(a==3 && b==0)) continue;
        int body = m->geom_bodyid[c.geom[second ? 1 : 0]];
        double f6[6];
        mj_contactForce(m, d, i, f6);
        double load = std::max(0., f6[0]);
        loads[groups[body]] += load;
        double f[3];
        mju_scl3(f, c.frame, second ? load : -load);
        mj_applyFT(m,d,f,zero,c.pos,body,tau);
    }
}

// Map per-finger PI pressure errors back into joint torques.
static int hand_pressure(const mjModel *m, mjData *d, const int *groups,
                             const int *body, const double *loads, const double *pos,
                             const double *axes, int n, const double *target, double *filtered,
                             unsigned char *previous, double *integral, double *tau,
                             double kp, double ki, int minimum) {
    double force[6] = {}, level[6];
    int active = 0;
    for (int i=0; i<n; ++i) {
        if (body[i]<0 || body[i]>=m->nbody) return -1;
        force[groups[body[i]]] += loads[i];
    }
    for (int j=0; j<6; ++j) {
        filtered[j] = previous[j] ? .5*(filtered[j]+force[j]) : force[j];
        previous[j] = force[j]>.2;
        active += previous[j];
        const double error = target[j]-filtered[j];
        integral[j] = std::clamp(previous[j] ? integral[j]+.02*error : .5*integral[j],-1.,1.);
        level[j] = previous[j] ? kp*error + ki*integral[j] : 0.;
    }
    bool change = false;
    for (int j=0; j<6; ++j) {
        if (active<minimum) level[j] = std::min(0.,level[j]);
        change |= level[j]!=0.;
        level[j] /= std::max(.2,force[j]);
    }
    if (!change) return 0;
    std::fill_n(tau,m->nv,0.);
    const double zero[3] = {};
    for (int i=0; i<n; ++i) {
        double f[3];
        mju_scl3(f,axes+9*i,level[groups[body[i]]]*loads[i]);
        mj_applyFT(m,d,f,zero,pos+3*i,body[i],tau);
    }
    return 1;
}

namespace {
constexpr int N = 28;
constexpr int CAP = 64;
using Row = std::array<double,N>;
}

// Points and their native Jacobians are identical to separate calls to mj_jac.
extern "C" int point_jac(const mjModel *m, mjData *fk, int n, int nv,
                         const int *ids, const double *xyz, double *jac) {
    static_assert(sizeof(mjtNum) == sizeof(double));
    if (m->nv != nv) return -1;
    for (int i=0; i<n; ++i) {
        if (ids[i] < 0 || ids[i] >= m->nbody) return -1;
        mj_jac(m,fk,jac+i*3*nv,nullptr,xyz+i*3,ids[i]);
    }
    return 0;
}

extern "C" int prepare(int points, int squeeze, int palm,
                       const int *ids, const double *loads, const double *J, const double *scale,
                       double *T, double *B, int *indices, const double *lo, const double *hi) {
    if (points <= 0 || points > CAP) return -1;
    // First-occurrence map avoids assumptions on the number of scene bodies.
    double totals[CAP]{}, shares[CAP]{};
    int count=0, key[CAP], body[CAP];
    for (int i=0; i<points; ++i) {
        int k=0;
        while (k<count && body[k]!=ids[i]) ++k;
        if (k==count) body[count++]=ids[i];
        key[i]=k;
        totals[k]+=loads[i];
    }
    Row rows[CAP]{};
    bool active[N]{};
    for (int i=0; i<points; ++i) {
        const int k=key[i];
        if (totals[k]>=.2 && ids[i]!=palm) shares[i]=loads[i]/totals[k];
        const double *jac=J+i*3*N;
        for (int j=0; j<N; ++j) {
            rows[k][j]+=jac[j]*shares[i];
            active[j] |= jac[j]!=0. || jac[N+j]!=0. || jac[2*N+j]!=0.;
        }
    }
    for (int k=0; k<count; ++k) {
        for (int j=0; j<N; ++j) rows[k][j] *= (j<6 ? 150. : 330.);
    }
    int d=0;
    for (int j=0; j<N; ++j) {
        if (!active[j] || (squeeze && lo[j]==hi[j])) continue;
        int n=0;
        bool any=false;
        for (int i=0; i<points; ++i) {
            if (!squeeze) {
                T[2*i]   = J[(i*3+1)*N+j]*scale[j];
                T[2*i+1] = J[(i*3+2)*N+j]*scale[j];
            }
            if (loads[i]>0.) {
                B[n]=shares[i]*rows[key[i]][j]*scale[j];
                any |= B[n++]!=0.;
            }
        }
        if (!squeeze || any) {
            indices[d++]=j;
            T+=2*points;
            B+=n;
        }
    }
    return d;
}

static int sample_contacts(const mjModel *m, const mjData *source, mjData *d,
                               double *state, const int *category, int capacity,
                               int *body, double *pos, double *axes, double *loads) {
    static_assert(sizeof(mjtNum) == sizeof(double));
    mj_getState(m, source, state, mjSTATE_INTEGRATION);
    mj_setState(m, d, state, mjSTATE_INTEGRATION);
    // Contacts and their constraint addresses are determined at the position
    // stage. Without hand contact the policy needs no forces, even if other
    // objects rest on a table. Never skip the simulation's own dynamics.
    mj_fwdPosition(m, d);
    for (int i = 0; i < d->ncon; ++i) {
        const mjContact& c = d->contact[i];
        if (c.efc_address < 0 || c.geom[0] < 0 || c.geom[1] < 0) continue;
        const int a = category[c.geom[0]], b = category[c.geom[1]];
        if ((a == 3 && (b == 0 || b == 2)) || (b == 3 && (a == 0 || a == 2))) {
            mj_forwardSkip(m, d, mjSTAGE_POS, 1);
            break;
        }
    }
    for (int j = 0; j < mjNWARNING; ++j)
        if (d->warning[j].number) return -1;
    int n = 0;
    for (int i = 0; i < d->ncon; ++i) {
        const mjContact &c = d->contact[i];
        if (c.efc_address < 0 || c.geom[0] < 0 || c.geom[1] < 0) continue;
        const int a = category[c.geom[0]], b = category[c.geom[1]];
        bool reverse = a == 2 && b == 3;
        if (!reverse && !(a == 3 && b == 2)) continue;
        if (n == capacity) return -2;
        body[n] = m->geom_bodyid[c.geom[reverse ? 1 : 0]];
        mju_copy3(pos + 3*n, c.pos);
        mju_copy(axes + 9*n, c.frame, 9);
        if (reverse) for (int j = 0; j < 6; ++j) axes[9*n + j] *= -1.;
        double f[6];
        mj_contactForce(m, d, i, f);
        loads[n++] = std::max(0., f[0]);
    }
    return n;
}

namespace {
// Refreshed once per attempt. Python owns the corresponding State and its arrays.
struct State {
    double q[29], last[N], bias[22], filtered[6], integral[6], stalled;
    unsigned char previous[6];
};
constexpr double target[6] = {16., 8., 6., 5., 4., 0.};

void displacement(const double* q, const double* ref, double* du) {
    double local[3];
    mju_sub3(du, ref, q);
    mju_subQuat(local, ref + 3, q + 3);
    mju_rotVecQuat(du + 3, local, q + 3);
    for (int i=6; i<N; ++i) du[i] = ref[i+1] - q[i+1];
}

void rotate(double* q, const double* du) {
    if (du[0] == 0 && du[1] == 0 && du[2] == 0) return;
    double inv[4], local[3];
    mju_negQuat(inv, q + 3);
    mju_rotVecQuat(local, du, inv);
    mju_quatIntegrate(q + 3, local, 1.);
}

void advance(double* q, const double* du) {
    mju_addTo3(q, du);
    rotate(q, du + 3);
    for (int i=6; i<N; ++i) q[i+1] += du[i];
}
}  // namespace

extern "C" int feedback_size() { return sizeof(State); }

extern "C" void advance_control(State* s, const double* u, const double* scale) {
    double du[N];
    for (int i=0; i<N; ++i) {
        s->last[i] = u[i];
        du[i] = u[i] * scale[i];
    }
    advance(s->q, du);
}

// Measure the true endpoint on a copy. No background force or control is
// applied to the integrator. Non-contact tracking has a box-constrained
// closed-form solution. A positive return requests one conic contact solve.
extern "C" int feedback(
        const mjModel* m, const mjData* source, mjData* d, double* snapshot,
        const int* category, const int* groups, const int* fingers,
        const double* limits, const double* max_step, const double* scale,
        double* tau, State* s, double* lo, double* hi, double* desired,
        int capacity, int* body, double* pos, double* axes, double* loads,
        const double* nominal, int entry, int squeeze, double lag_angle) {
    int n = sample_contacts(m, source, d, snapshot, category, capacity, body, pos, axes, loads);
    if (n < 0) return n;
    double ref[29], response[22]{};
    mju_copy(ref, nominal, 29);
    if (!entry && !squeeze) {
        if (n == 0) {
            for (int i=0; i<6; ++i) {
                s->previous[i] = false;
                s->integral[i] *= .5;
            }
        } else {
            int changed = hand_pressure(m, d, groups, body, loads, pos, axes, n, target,
                                        s->filtered, s->previous, s->integral, tau, .2, .6, 2);
            if (changed < 0) return -3;
            if (changed) {
                for (int i=0; i<22; ++i) {
                    response[i] = std::clamp(tau[6+i] / m->actuator_gainprm[i*mjNGAIN], -.08, .08);
                }
            }
        }
    }
    if (!squeeze) {
        double background[6], support[6]{}, lag[N];
        hand_background(m, d, category, groups, background, tau);
        for (int i=0; i<n; ++i) support[groups[body[i]]] += loads[i];
        for (int i=0; i<22; ++i) {
            const double gain = m->actuator_gainprm[i*mjNGAIN];
            double change = std::clamp(tau[6+i] / gain, -.24, .24);
            change *= 1. - std::min(1., support[fingers[i]]);
            s->bias[i] = .6*s->bias[i] + .4*change;
            ref[i+7] += s->bias[i];
        }
        displacement(d->qpos, s->q, lag);
        double env_load = 0., target_load = 0.;
        for (int i=0; i<6; ++i) {
            env_load += background[i];
            target_load += support[i];
        }
        double stress = std::clamp((env_load-10.)/20., 0., 1.);
        stress *= std::clamp((lag_angle-.05)/.05, 0., 1.);
        stress *= std::max(0., 1.-target_load/5.);
        s->stalled = std::max(stress, .92*s->stalled);
        if (s->stalled > 0) {
            ref[0] += .9*s->stalled*std::clamp(-.12*lag[4], -.012, .012);
            ref[1] += .9*s->stalled*std::clamp( .12*lag[3], -.012, .012);
        }
        for (int i=3; i<6; ++i) lag[i] = .7*std::clamp(lag[i], -.14, .14);
        rotate(ref, lag+3);
        for (int i=0; i<22; ++i) ref[i+7] += response[i];
    }
    for (int i=0; i<N; ++i) {
        double lower = -max_step[i], upper = max_step[i];
        if (i >= 6) {
            lower = std::max(lower, limits[i-6] - s->q[i+1]);
            upper = std::min(upper, limits[22+i-6] - s->q[i+1]);
        }
        lo[i] = lower / scale[i];
        hi[i] = upper / scale[i];
    }
    displacement(s->q, ref, desired);
    if (entry) {
        bool clipped = false;
        for (int i=0; i<N; ++i) {
            const double v = std::clamp(desired[i], lo[i]*scale[i], hi[i]*scale[i]);
            clipped |= v != desired[i];
            desired[i] = v;
        }
        if (clipped) advance(s->q, desired);
        else mju_copy(s->q, ref, 29);
        return 0;
    }
    if (!squeeze) for (int i=0; i<N; ++i) desired[i] /= scale[i];
    if (n && (!squeeze || *std::max_element(loads, loads+n) > 0.)) return n;
    double u[N]{};
    if (!squeeze) {
        for (int i=0; i<N; ++i)
            u[i] = std::clamp((desired[i] + .1*s->last[i]) / (1.+.025+.1), lo[i], hi[i]);
    }
    advance_control(s, u, scale);
    return 0;
}

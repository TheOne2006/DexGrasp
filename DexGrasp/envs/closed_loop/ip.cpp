// Dense reduced-space Nesterov-Todd predictor-corrector for LightMPC.
// Tangential increments and cone duals are eliminated point-wise.
#include <array>
#include <cmath>
#include <algorithm>
#include <limits>
namespace {
using std::array;
using std::sqrt;
using std::max;
using std::min;
using std::abs;
constexpr int D=29, M=64;
using Row=array<double,D>;
using Wrench=array<double,6>;
using Vec=array<double,3>;

template<int K>
bool factor(array<double,K> *A,int n) {
    // In-place lower factor using columns of the upper triangular storage.
    for (int i=0; i<n; ++i) {
        if (!(A[i][i]>0)) return false;
        const double inv=1./sqrt(A[i][i]);
        A[i][i]=inv;
        for (int j=i+1; j<n; ++j) A[i][j]*=inv;
        for (int k=i+1; k<n; ++k)
            for (int j=k; j<n; ++j) A[k][j]-=A[i][k]*A[i][j];
    }
    return true;
}

template<int K>
inline void forward(const array<double,K>* A, double* v,int n) {
    for (int i=0;i<n;++i) {
        v[i]*=A[i][i];
        for (int j=i+1;j<n;++j) v[j]-=A[i][j]*v[i];
    }
}

template<int K>
inline void backward(const array<double,K>* A, double* v,int n) {
    for (int i=n-1;i>=0;--i) {
        for (int j=i+1;j<n;++j) v[i]-=A[i][j]*v[j];
        v[i]*=A[i][i];
    }
}

struct Linear {
    // Standard nonnegative scalar with s = b + a*x
    double s,z=1.,ds=0.,dz=0.,rp,scale,c;
    Row a{};
    void setup(double value) {
        s=max(value,.1);
        rp=value-s;
    }
    void predict(double corr) {
        const double target= corr==0 ? 0 : (corr-ds*dz)/s;
        c=target-scale*rp;
    }
};

#define DEXGRASP_CPU_CONE
#include "cone.h"
#undef DEXGRASP_CPU_CONE
using Cone = ConeStep;

struct Solver {
    int n,d,l;
    double gamma;
    Row u{},Q{},grad{};
    Row P[D]{}, J[D]{}, Y[6]{}, N[6]{};
    Wrench rhs{}, K[6]{}, residual{};
    Linear linear[D*2];
    Cone cone[M];
    double du[D], mu, gap, alpha, mu_aff, primal, dual, objective;

    void evaluate() {
        gap=primal=dual=objective=0.;
        for (int i=0;i<6;++i) {
            residual[i]=rhs[i];
            for (int j=0;j<d;++j) residual[i]+=N[i][j]*u[j];
        }
        for (int k=0;k<n;++k) {
            auto& c=cone[k];
            gap+=dot(c.s,c.z);
            primal=max(primal,abs(c.rp));
            for (int i=0;i<6;++i) residual[i]+=c.E[0][i]*c.s[1]+c.E[1][i]*c.s[2];
        }
        for (int k=0;k<l;++k) {
            auto& c=linear[k];
            gap+=c.s*c.z;
            primal=max(primal,abs(c.rp));
        }
        mu=gap/(l+n);
        for (int i=0;i<d;++i) {
            double g=Q[i];
            for (int j=0;j<d;++j) g+=P[i][j]*u[j];
            grad[i]=g;
            objective+=.5*(g+Q[i])*u[i];
        }
        Row r=grad;
        for (int i=0;i<6;++i) {
            objective+=.5*gamma*residual[i]*residual[i];
            for (int j=0;j<d;++j) r[j]+=gamma*residual[i]*N[i][j];
        }
        for (int k=0;k<l;++k) {
            auto& c=linear[k];
            for (int j=0;j<d;++j) r[j]-=c.a[j]*c.z;
        }
        for (int k=0;k<n;++k) {
            auto& c=cone[k];
            for (int j=0;j<d;++j) r[j]-=c.a[j]*c.z[0];
            for (int t=0;t<2;++t) {
                double z=-c.z[t+1];
                for(int i=0;i<6;++i) z+=c.E[t][i]*gamma*residual[i];
                dual=max(dual,abs(z));
            }
        }
        for (int j=0;j<d;++j) dual=max(dual,abs(r[j]));
    }

    // Eliminate the two tangential forces per point analytically.
    // The reduced system is J du + N_eff^T y = b, N_eff du - K y = -c.
    // J includes the box and pressure barriers, K includes the inverse
    // balance weight and the responses of all eliminated tangential pairs.
    bool assemble() {
        for(int i=0;i<d;++i) J[i]=P[i];
        for(int i=0;i<6;++i) {
            Y[i]=N[i];
            K[i]={};
            K[i][i]=1./gamma;
        }
        for(int k=0;k<l;++k) {
            auto& c=linear[k];
            c.scale=c.z/c.s;
            for(int i=0;i<d;++i) if(c.a[i]!=0.) {
                double coeff=c.scale*c.a[i];
                for(int j=i;j<d;++j) J[i][j]+=coeff*c.a[j];
            }
        }
        for(int k=0;k<n;++k) {
            auto& c=cone[k];
            if(!c.scaling()) return false;
            for(int i=0;i<d;++i) if(c.a[i]!=0.) {
                double coeff=(c.beta/c.q)*c.a[i];
                for(int j=i;j<d;++j) J[i][j]+=coeff*c.a[j];
            }
            for(int i=0;i<6;++i) {
                const double a=c.E[0][i], b=c.E[1][i], h=a*c.h1+b*c.h2;
                for(int j=0;j<d;++j) Y[i][j]-=h*c.a[j];
                const double g1=a*c.a11+b*c.a12,g2=a*c.a12+b*c.a22;
                for(int j=i;j<6;++j) K[i][j]+=g1*c.E[0][j]+g2*c.E[1][j];
            }
        }
        if(!factor<6>(K,6)) return false;
        // Y = L_K^{-1} N_eff. Schur complement J += Y^T Y.
        for(int i=0;i<6;++i) {
            for(int j=0;j<d;++j) Y[i][j]*=K[i][i];
            for(int k=i+1;k<6;++k)
                for(int j=0;j<d;++j) Y[k][j]-=K[i][k]*Y[i][j];
        }
        for(int k=0;k<6;++k)
            for(int i=0;i<d;++i)
                for(int j=i;j<d;++j) J[i][j]+=Y[k][i]*Y[k][j];
        return factor<D>(J,d);
    }

    // Compute the residual in physical units before multiplying by an ill-
    // conditioned inverse tangential block. Iterative refinement reuses the
    // same two factorizations, preserving the original SOCP tolerances.
    void refine(const Wrench& y) {
        Wrench dy=residual;
        for(int i=0;i<6;++i) {
            dy[i]-=y[i]/gamma;
            for(int j=0;j<d;++j) dy[i]+=N[i][j]*du[j];
        }
        for(int k=0;k<n;++k) {
            auto& c=cone[k];
            for(int i=0;i<6;++i)
                dy[i]+=c.E[0][i]*c.ds[1]+c.E[1][i]*c.ds[2];
        }
        double error=0.;
        for(double x:dy) error=max(error,abs(x));
        if (error<1.e-10) return;
        Row dx{};
        forward<6>(K,dy.data(),6);
        for(int i=0;i<6;++i)
            for(int j=0;j<d;++j) dx[j]-=Y[i][j]*dy[i];
        forward<D>(J,dx.data(),d);
        backward<D>(J,dx.data(),d);
        for(int i=0;i<6;++i)
            for(int j=0;j<d;++j) dy[i]+=Y[i][j]*dx[j];
        backward<6>(K,dy.data(),6);
        for(int j=0;j<d;++j) du[j]+=dx[j];
        for(int k=0;k<n;++k) {
            auto& c=cone[k];
            double a=0., b=0., ax=0.;
            for(int i=0;i<6;++i) {
                a+=c.E[0][i]*dy[i];
                b+=c.E[1][i]*dy[i];
            }
            for(int j=0;j<d;++j) ax+=c.a[j]*dx[j];
            c.ds[0]+=ax;
            c.ds[1]-=c.a11*a+c.a12*b+c.h1*ax;
            c.ds[2]-=c.a12*a+c.a22*b+c.h2*ax;
            c.dz[0]+=c.h1*a+c.h2*b-(c.beta/c.q)*ax;
            c.dz[1]+=a;
            c.dz[2]+=b;
        }
    }
    void direction(double corr) {
        Wrench y=residual;
        for(int i=0;i<d;++i) du[i]=-grad[i];
        for(int k=0;k<l;++k) {
            auto& c=linear[k];
            c.predict(corr);
            for(int j=0;j<d;++j) du[j]+=c.c*c.a[j];
        }
        for(int k=0;k<n;++k) {
            auto& c=cone[k];
            c.predict(corr);
            const double f=c.C[0]-c.h1*c.C[1]-c.h2*c.C[2];
            for(int j=0;j<d;++j) du[j]+=f*c.a[j];
            for(int i=0;i<6;++i) y[i]+=c.E[0][i]*c.elim1+c.E[1][i]*c.elim2;
        }
        forward<6>(K,y.data(),6);
        for(int i=0;i<6;++i)
            for(int j=0;j<d;++j) du[j]-=Y[i][j]*y[i];
        forward<D>(J,du,d);
        backward<D>(J,du,d);
        for(int i=0;i<6;++i)
            for(int j=0;j<d;++j) y[i]+=Y[i][j]*du[j];
        backward<6>(K,y.data(),6);

        for(int k=0;k<n;++k) {
            auto& c=cone[k];
            double a=0., b=0., ax=0.;
            for(int i=0;i<6;++i) {
                a+=c.E[0][i]*y[i];
                b+=c.E[1][i]*y[i];
            }
            for(int j=0;j<d;++j) ax+=c.a[j]*du[j];
            double c1=c.C[1]-a,c2=c.C[2]-b;
            c.ds={ax+c.rp,c.a11*c1+c.a12*c2-c.h1*ax,c.a12*c1+c.a22*c2-c.h2*ax};
            c.dz={c.C[0]-c.z[0]-(c.beta/c.q)*ax-c.h1*c1-c.h2*c2,a-c.z[1],b-c.z[2]};
        }
        if (iteration>=12) refine(y);
        alpha=1.;
        double db=0.,da=0.;
        for(int k=0;k<l;++k) {
            auto& c=linear[k];
            double ax=0.;
            for(int j=0;j<d;++j) ax+=c.a[j]*du[j];
            c.ds=ax+c.rp;
            c.dz=c.c-c.z-c.scale*ax;
            if (c.ds<0.) alpha=min(alpha,-c.s/c.ds);
            if (c.dz<0.) alpha=min(alpha,-c.z/c.dz);
            db+=c.ds*c.z+c.dz*c.s;
            da+=c.ds*c.dz;
        }
        for(int k=0;k<n;++k) {
            auto& c=cone[k];
            alpha=bound(c.s,c.ds,alpha);
            alpha=bound(c.z,c.dz,alpha);
            db+=dot(c.ds,c.z)+dot(c.s,c.dz);
            da+=dot(c.ds,c.dz);
        }
        mu_aff=max(0.,gap+alpha*(db+alpha*da))/(l+n);
    }

    int iteration=0;
    bool step() {
        if (!assemble()) return false;
        direction(0.);
        const double ratio=min(1.,mu_aff/mu);
        direction(max(iteration>=12 ? 3.e-8*max(1.,abs(objective))/(l+n) : 0.,mu*ratio*ratio*ratio));
        if(!(alpha>1e-12)) return false;
        const double frac=.99*alpha;
        for(int j=0;j<d;++j) u[j]+=frac*du[j];
        for(int i=0;i<l;++i) {
            auto& c=linear[i];
            c.s+=frac*c.ds;
            c.z+=frac*c.dz;
            c.rp*=(1.-frac);
        }
        for(int i=0;i<n;++i) {
            auto& c=cone[i];
            for(int j=0;j<3;++j) {
                c.s[j]+=frac*c.ds[j];
                c.z[j]+=frac*c.dz[j];
            }
            c.rp*=(1.-frac);
        }
        return true;
    }
};
} // namespace

extern "C" int solve(int n, int d, int squeeze, const double *param, const double *B,
                     const double *Bsum, const double *H, const double *normalB,
                     const double *shear, const double *rhs, const double *lo, const double *hi,
                     const double *g, const int *indices, const double *F,
                     double tolerance, double *out, double *diagnostic) {
    if(n<1 || d<1 || d>D-1 || n>M || (squeeze!=0 && squeeze!=1)) return -4;
    Solver solver{};
    auto& v=solver;
    v.n=n;
    v.d=d+!squeeze;
    v.l=2*v.d;
    v.gamma=param[1];
    for (int i=0;i<6;++i) {
        v.rhs[i]=rhs[i];
        for (int j=0;j<d;++j) v.N[i][j]=normalB[i*d+j];
    }
    for (int i=0;i<d;++i) {
        if(!squeeze)
            for (int j=0;j<d;++j) v.P[i][j]=param[3]*H[i*d+j];
        v.P[i][i]+=param[0];
        const int j=indices[i];
        v.Q[i]=-g[j];
        v.linear[i].a[i]=1.;
        v.linear[i].setup(-lo[j]);
        v.linear[d+i].a[i]=-1.;
        v.linear[d+i].setup(hi[j]);
    }
    if (!squeeze) {
        v.P[d][d]=param[2];
        v.u[d]=max(0.,-param[5])+.1;
        auto& pos=v.linear[2*d];
        auto& excess=v.linear[2*d+1];
        pos.a[d]=excess.a[d]=1.;
        pos.setup(v.u[d]);
        excess.setup(v.u[d]+param[5]);
        for(int j=0;j<d;++j) excess.a[j]=-Bsum[j];
    }
    for (int i=0;i<n;++i) {
        auto& c=v.cone[i];
        c.setup(param[4]*F[i]);
        for(int j=0;j<d;++j) c.a[j]=param[4]*B[j*n+i];
        for(int j=0;j<6;++j)
            for(int k=0;k<2;++k) c.E[k][j]=shear[j*2*n+2*i+k];
    }
    // Stop by primal feasibility, stationarity, and complementarity. On a
    // numerical failure return a negative code without updating the motion.
    int iter=0;
    for (; iter<=32; ++iter) {
        v.evaluate();
        if (!std::isfinite(v.gap) || !std::isfinite(v.objective)) return -3;
        diagnostic[0]=v.primal;
        diagnostic[1]=v.dual;
        diagnostic[2]=v.gap;
        diagnostic[3]=v.objective;
        if(v.primal<1e-7 && v.dual<1e-6 && v.gap<tolerance*max(1.,abs(v.objective))) break;
        v.iteration=iter;
        if(!v.step()) return -1;
    }
    if (iter>32) return -2;
    std::copy(v.u.begin(),v.u.begin()+d,out);
    std::copy(v.residual.begin(),v.residual.end(),out+d);
    for (int i=0;i<n;++i) {
        out[d+6+i*2]=v.cone[i].s[1];
        out[d+6+i*2+1]=v.cone[i].s[2];
    }
    return iter;
}

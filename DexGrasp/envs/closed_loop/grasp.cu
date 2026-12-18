// Device-resident 50 Hz Sharpa policy. One cooperative warp owns a world.
// NVRTC compiles with --device-as-default-execution-space. All MJWarp inputs
// are single precision; controller state, reductions and KKT solves are double.
struct Vec {
    double v[3];
    double& operator[](int j) { return v[j]; }
    double operator[](int j) const { return v[j]; }
};
#include "cone.h"

constexpr unsigned FULL = 0xffffffffu;
constexpr int N=28, D=29, MAX_POINTS=64;
inline int lane() { return threadIdx.x; }
inline void sync() { __syncwarp(FULL); }
inline double sum(double x) {
    for(int i=16;i;i/=2) x+=__shfl_xor_sync(FULL,x,i);
    return x;
}
inline double maximum(double x) {
    for(int i=16;i;i/=2) x=max(x,__shfl_xor_sync(FULL,x,i));
    return x;
}
inline double clip(double x,double a,double b) {return min(max(x,a),b);}
inline double sat(double x,double limit) {return clip(x,-limit,limit);}

struct Box {
    double s,z,ds,dz,rp,scale,c;
    void setup(double x) {
        s=max(x,.1); rp=x-s; z=1.; ds=dz=0.;
    }
    void predict(double corr) { c=(corr==0. ? 0. : (corr-ds*dz)/s)-scale*rp; }
};
struct Cone: ConeStep {
    double a[D], E[2][6];
};

// Same predictor/corrector as ip.cpp. The two signed unit rows per coordinate
// are implicit. The upper bound of the optional pressure variable is replaced
// by the excess pressure inequality e^T du >= -s.
template<int M>
struct Problem {
    double P[D][D], Nw[6][D], rhs[6], u[D], Q[D], e[D], grad[D], residual[6];
    double L[6+D][6+D], x[6+D], dx[6+D];
    Box box[2*D];
    Cone cone[M];
    int d,n;
    bool track;
    double gamma;

    // K = 6x6 wrench response, J = reduced motion+pressure system.
    // Factor K, transform Y and factor J+Y^T K^-1 Y in one triangular array.
    bool factor() {
        int t=lane(), m=6+d;
        for(int i=0;i<m;++i) {
            double p=L[i][i];
            sync();
            if (!(p>0.)) return false;
            double inv=1./sqrt(p);
            if(t==0) L[i][i]=inv;
            for(int j=i+1+t;j<m;j+=32) L[i][j]*=inv;
            sync();
            for(int j=i+1+t;j<m;j+=32) {
                double v=L[i][j];
                for(int k=i+1;k<=j;++k)
                    L[k][j]+=(i<6 && k>=6 ? v : -v)*L[i][k];
            }
            sync();
        }
        return true;
    }
    void triangular(double *v) {
        int t=lane(), m=6+d;
        for(int i=0;i<m;++i) {
            double b=v[i]*L[i][i];
            sync();
            if(t==0) v[i]=b;
            for(int j=i+1+t;j<m;j+=32) v[j]-=L[i][j]*b;
            sync();
        }
        for(int i=m-1;i>=0;--i) {
            double b=v[i]*L[i][i];
            sync();
            if(t==0) v[i]=b;
            for(int j=t;j<i;j+=32) v[j]+=(j<6 && i>=6 ? b : -b)*L[j][i];
            sync();
        }
    }
    bool assemble() {
        int t=lane();
        for(int k=t;k<2*d;k+=32) box[k].scale=box[k].z/box[k].s;
        bool ok=true;
        for(int k=t;k<n;k+=32) if(!cone[k].scaling()) ok=false;
        if(!__all_sync(FULL,ok)) return false;
        sync();
        for(int a=t;a<36;a+=32) {
            int i=a/6,j=a%6;
            if(i>j) continue;
            double h=i==j ? 1./gamma : 0.;
            for(int k=0;k<n;++k) {
                auto &c=cone[k];
                double l=c.E[0][i],r=c.E[1][i];
                h+=(l*c.a11+r*c.a12)*c.E[0][j]+(l*c.a12+r*c.a22)*c.E[1][j];
            }
            L[i][j]=h;
        }
        for(int a=t;a<6*d;a+=32) {
            int i=a/d,j=a%d;
            double v=Nw[i][j];
            for(int k=0;k<n;++k){
                auto &c=cone[k];
                v-=(c.E[0][i]*c.h1+c.E[1][i]*c.h2)*c.a[j];
            }
            L[i][6+j]=v;
        }
        for(int a=t;a<d*d;a+=32) {
            int i=a/d,j=a%d;
            if(i>j) continue;
            double v=P[i][j];
            if(i==j) {
                v+=box[i].scale;
                if(!track || i<d-1) v+=box[d+i].scale;
            }
            if(track) v+=box[2*d-1].scale*e[i]*e[j];
            for(int k=0;k<n;++k) {
                auto &c=cone[k];
                v+=(c.beta/c.q)*c.a[i]*c.a[j];
            }
            L[i+6][j+6]=v;
        }
        sync();
        return factor();
    }
    void refine() {
        int t=lane();
        double err=0.;
        if(t<6) {
            double v=residual[t]-x[t]/gamma;
            for(int j=0;j<d;++j) v+=Nw[t][j]*x[6+j];
            for(int k=0;k<n;++k) {
                auto &c=cone[k];
                v+=c.E[0][t]*c.ds[1]+c.E[1][t]*c.ds[2];
            }
            dx[t]=v; err=abs(v);
        }
        if(maximum(err)<1.e-10) return;
        if(t<d) dx[6+t]=0.;
        sync();
        triangular(dx);
        if(t<d) x[6+t]+=dx[6+t];
        for(int k=t;k<n;k+=32) {
            auto &c=cone[k];
            double a=0.,b=0.,ax=0.;
            for(int i=0;i<6;++i) { a+=c.E[0][i]*dx[i]; b+=c.E[1][i]*dx[i]; }
            for(int j=0;j<d;++j) ax+=c.a[j]*dx[6+j];
            c.ds[0]+=ax;
            c.ds[1]-=c.a11*a+c.a12*b+c.h1*ax;
            c.ds[2]-=c.a12*a+c.a22*b+c.h2*ax;
            c.dz[0]+=c.h1*a+c.h2*b-(c.beta/c.q)*ax;
            c.dz[1]+=a; c.dz[2]+=b;
        }
        sync();
    }
    double direction(double corr,int iter,double gap,double& affine) {
        int t=lane();
        for(int k=t;k<2*d;k+=32) box[k].predict(corr);
        for(int k=t;k<n;k+=32) cone[k].predict(corr);
        sync();
        if(t<6) {
            double v=residual[t];
            for(int k=0;k<n;++k) {
                auto &c=cone[k];
                v+=c.E[0][t]*c.elim1+c.E[1][t]*c.elim2;
            }
            x[t]=v;
        }
        if(t<d) {
            double v=-grad[t]+box[t].c;
            if(!track || t<d-1) v-=box[d+t].c;
            if(track) v+=e[t]*box[2*d-1].c;
            for(int k=0;k<n;++k) {
                auto &c=cone[k];
                v+=(c.C[0]-c.h1*c.C[1]-c.h2*c.C[2])*c.a[t];
            }
            x[6+t]=v;
        }
        sync();
        triangular(x);
        for(int k=t;k<n;k+=32) {
            auto &c=cone[k];
            double a=0.,b=0.,ax=0.;
            for(int i=0;i<6;++i) { a+=c.E[0][i]*x[i]; b+=c.E[1][i]*x[i]; }
            for(int j=0;j<d;++j) ax+=c.a[j]*x[6+j];
            double c1=c.C[1]-a,c2=c.C[2]-b;
            c.ds={ax+c.rp,c.a11*c1+c.a12*c2-c.h1*ax,c.a12*c1+c.a22*c2-c.h2*ax};
            c.dz={c.C[0]-c.z[0]-(c.beta/c.q)*ax-c.h1*c1-c.h2*c2,a-c.z[1],b-c.z[2]};
        }
        sync();
        if(iter>=12) refine();
        double alpha=1.,da=0.,db=0.;
        for(int k=t;k<2*d;k+=32) {
            auto &c=box[k];
            double ax=k<d ? x[6+k] : -x[6+k-d];
            if(track && k==2*d-1) {
                ax=0.;
                for(int j=0;j<d;++j) ax+=e[j]*x[6+j];
            }
            c.ds=ax+c.rp; c.dz=c.c-c.z-c.scale*ax;
            if(c.ds<0.) alpha=min(alpha,-c.s/c.ds);
            if(c.dz<0.) alpha=min(alpha,-c.z/c.dz);
            db+=c.ds*c.z+c.dz*c.s; da+=c.ds*c.dz;
        }
        for(int k=t;k<n;k+=32) {
            auto &c=cone[k];
            alpha=bound(c.s,c.ds,alpha); alpha=bound(c.z,c.dz,alpha);
            db+=dot(c.ds,c.z)+dot(c.s,c.dz); da+=dot(c.ds,c.dz);
        }
        alpha=-maximum(-alpha);
        affine=max(0.,gap+alpha*(sum(db)+alpha*sum(da)))/(2*d+n);
        return alpha;
    }
    int solve() {
        int t=lane();
        for(int iter=0;iter<=32;++iter) {
            double gap=0.,primal=0.,dual=0.,obj=0.;
            if(t<6) {
                double r=rhs[t];
                for(int j=0;j<d;++j) r+=Nw[t][j]*u[j];
                for(int k=0;k<n;++k) {
                    auto &c=cone[k];
                    r+=c.E[0][t]*c.s[1]+c.E[1][t]*c.s[2];
                }
                residual[t]=r; obj+=.5*gamma*r*r;
            }
            sync();
            if(t<d) {
                double g=Q[t];
                for(int j=0;j<d;++j) g+=P[t][j]*u[j];
                grad[t]=g;
                obj+=.5*(g+Q[t])*u[t];
                for(int i=0;i<6;++i) g+=gamma*residual[i]*Nw[i][t];
                g-=box[t].z;
                if(!track || t<d-1) g+=box[d+t].z;
                if(track) g-=e[t]*box[2*d-1].z;
                for(int k=0;k<n;++k) g-=cone[k].a[t]*cone[k].z[0];
                dual=abs(g);
            }
            for(int k=t;k<2*d;k+=32) {
                auto &b=box[k]; gap+=b.s*b.z; primal=max(primal,abs(b.rp));
            }
            for(int k=t;k<n;k+=32) {
                auto &c=cone[k]; gap+=dot(c.s,c.z); primal=max(primal,abs(c.rp));
                for(int a=0;a<2;++a) {
                    double z=-c.z[a+1];
                    for(int i=0;i<6;++i) z+=c.E[a][i]*gamma*residual[i];
                    dual=max(dual,abs(z));
                }
            }
            gap=sum(gap); obj=sum(obj);
            primal=maximum(primal); dual=maximum(dual);
            if(!isfinite(gap) || !isfinite(obj)) return -3;
            if(primal<1.e-7 && dual<1.e-6 && gap<1.e-7*max(1.,abs(obj))) return iter;
            if(iter==32 || !assemble()) return -1;
            double mu=gap/(2*d+n),aff;
            direction(0.,iter,gap,aff);
            double r=min(1.,aff/mu);
            double alpha=direction(max(iter>=12 ? 3.e-8*max(1.,abs(obj))/(2*d+n) : 0.,
                                       mu*r*r*r),iter,gap,aff);
            if(!(alpha>1.e-12)) return -2;
            double f=.99*alpha;
            if(t<d) u[t]+=f*x[t+6];
            for(int k=t;k<2*d;k+=32) {
                auto &b=box[k]; b.s+=f*b.ds; b.z+=f*b.dz; b.rp*=1.-f;
            }
            for(int k=t;k<n;k+=32) {
                auto &c=cone[k];
                for(int i=0;i<3;++i) { c.s[i]+=f*c.ds[i]; c.z[i]+=f*c.dz[i]; }
                c.rp*=1.-f;
            }
            sync();
        }
        return -4;
    }
};

// Control coordinates: xyz, world rotation-vector, then 22 hinge increments.
inline Vec add(Vec a,Vec b){return {a[0]+b[0],a[1]+b[1],a[2]+b[2]};}
inline Vec mul(Vec a,double b){return {a[0]*b,a[1]*b,a[2]*b};}
inline Vec sub(Vec a,Vec b){return add(a,mul(b,-1.));}
inline Vec cross(Vec a,Vec b){
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
template<class T> inline Vec vec(const T* p){return {p[0],p[1],p[2]};}
inline Vec basis(int j){return {double(j==0),double(j==1),double(j==2)};}
struct Quat {
    double w;
    Vec v;
    Quat inv() const {return {w,mul(v,-1.)};}
    Quat operator*(Quat b) const {
        return {w*b.w-dot(v,b.v),add(add(mul(v,b.w),mul(b.v,w)),cross(v,b.v))};
    }
    Vec rot(Vec p) const {return add(p,mul(cross(v,add(cross(v,p),mul(p,w))),2.));}
    Vec log() const {
        double s=sqrt(dot(v,v));
        if(s==0.) return {};
        double r=2.*atan2(s,w);
        if(r>3.141592653589793) r-=6.283185307179586;
        return mul(v,r/s);
    }
    Quat unit() const {
        double k=1./sqrt(w*w+dot(v,v));
        return {w*k,mul(v,k)};
    }
};
template<class T> inline Quat quat(const T* p){return {p[0],vec(p+1)};}
inline Quat rotation(Vec v) {
    double r=sqrt(dot(v,v));
    return {cos(.5*r),mul(v,r==0.? .5 : sin(.5*r)/r)};
}
inline double scale(int j){return j<3?.003:(j<6?.03:.06);}

struct Point {
    Vec pos,axis[3],fk;
    double load,share;
    int link,group;
    bool target;
};
template<int CAP>
struct Patch {
    int positive[CAP],targets[CAP];
    Point pts[CAP];
    double normal[CAP][N],T[2*CAP][N],B[CAP][N];
};
struct State {
    double q[29],last[N],filtered[6],active[6],integral[6],bias[22],stall,latch;
};
static_assert(sizeof(State)==99*sizeof(double));
static_assert(sizeof(Patch<MAX_POINTS>)<=69632);
struct Control {
    double lo[N],hi[N],g[N],out[N],levels[6],force[6],environment[6],shift[3],angle[3];
    int index[N],n,nt;
};
struct Sensor {
    const float *pos,*quat,*anchor,*axis;
    Vec jac(int j, Vec p) const {
        return cross(vec(axis+3*(j+1)),sub(p,vec(anchor+3*(j+1))));
    }
};
extern "C" __global__ void collect(
        const int* nacon,const int *world,const int *geom,const int *address,
        const int *body,const int *kind,const int *clock,const int *lengths,
        int* count,int* ids,const int* overflow,int* history,int cap,int stride,int worlds) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<worlds && *clock<lengths[i]) history[i]|=overflow[i];
    if(i>=cap || i>=nacon[0] || address[stride*i]<0) return;
    int w=world[i];
    if(*clock>=lengths[w]) return;
    int a=geom[2*i],b=geom[2*i+1];
    if(a<0 || b<0) return;
    int ka=kind[body[a]], kb=kind[body[b]];
    if((ka==3)==(kb==3)) return;
    int j=atomicAdd(count+w,1);
    if(j<CONTACT_CAPACITY) ids[w*CONTACT_CAPACITY+j]=i;
}

template<int CAP>
inline void adjust(Control &c,State &s,Patch<CAP> &p,int count,Sensor live,Sensor fk,
                   const int *chain,const int *finger,const double *cal,int palm,
                   const float *qpos,const float *ctrl,const float *pos,const float *rot) {
    int t=lane();
    bool track=!s.latch;
    if(t<6){
        double a=0.,b=0.;
        for(int i=0;i<count;++i) if(p.pts[i].group==t) {
            if(p.pts[i].target) a+=p.pts[i].load;
            else b+=p.pts[i].load;
        }
        c.force[t]=a; c.environment[t]=b;
    }
    sync();
    if(t==0) {
        c.n=0; c.nt=0;
        for(int i=0;i<count;++i) if(p.pts[i].target) {
            p.targets[c.nt++]=i;
            if(p.pts[i].load>0.) p.positive[c.n++]=i;
        }
        if(track) {
            double ext=0.,target=0.;
            int groups=0;
            for(int a=0;a<6;++a) {
                ext+=c.environment[a]; target+=c.force[a]; groups+=c.force[a]>.2;
            }
            constexpr double wanted[6]={16.,8.,6.,5.,4.,0.};
            for(int a=0;a<6;++a) {
                double f=c.force[a];
                s.filtered[a]=s.active[a] ? .5*(s.filtered[a]+f) : f;
                s.active[a]=f>.2;
                double err=wanted[a]-s.filtered[a];
                s.integral[a]=sat(s.active[a] ? s.integral[a]+.02*err : .5*s.integral[a],1.);
                double level=s.active[a] ? .2*err+.6*s.integral[a] : 0.;
                c.levels[a]=(groups<2 ? min(0.,level) : level)/max(.2,f);
            }
            auto last=quat(s.q+3);
            Vec lag=(last*quat(qpos+3).inv()).log();
            double stress=clip((ext-10.)/20.,0.,1.)*clip((sqrt(dot(lag,lag))-.05)/.05,0.,1.)
                          *max(0.,1.-target/5.);
            s.stall=max(stress,.92*s.stall);
            Vec dx=cross(lag,{0.,0.,-.12}),w;
            for(int j=0;j<3;++j) {
                c.shift[j]=.9*s.stall*sat(dx[j],.012);
                w[j]=.7*sat(lag[j],.14);
            }
            Vec delta=(rotation(w)*quat(rot)*last.inv()).log();
            for(int j=0;j<3;++j) c.angle[j]=delta[j];
        }
    }
    sync();
    for(int k=t;k<c.nt;k+=32) {
        auto &pt=p.pts[p.targets[k]];
        double total=0.;
        for(int i=0;i<c.nt;++i) {
            const auto &other=p.pts[p.targets[i]];
            if(pt.link==other.link) total+=other.load;
        }
        pt.share=(total>=.2 && pt.link!=palm) ? pt.load/total : 0.;
    }
    sync();
    if(t<N) {
        int j=t-6;
        double limit=t<3?.015:(t<6?.16:cal[44+j]);
        double lo=-limit,hi=limit;
        bool active=t<6;
        double tau=0.,ext=0.;
        if(j>=0) {
            lo=max(lo,cal[j]-s.q[7+j]); hi=min(hi,cal[22+j]-s.q[7+j]);
            for(int k=0;k<count;++k) {
                auto &pt=p.pts[k];
                if(!(chain[pt.link]&(1<<j))) continue;
                double h=dot(live.jac(j,pt.pos),pt.axis[0])*pt.load;
                if(pt.target) tau+=h*c.levels[pt.group];
                else ext-=h;
            }
        }
        c.lo[t]=lo/scale(t); c.hi[t]=hi/scale(t);
        c.out[t]=0.; c.g[t]=0.;
        if(track) {
            double delta;
            if(t<3) delta=pos[t]+c.shift[t]-s.q[t];
            else if(t<6) delta=c.angle[t-3];
            else {
                double kp=cal[66+j], room=1.-min(1.,c.force[finger[j]]);
                s.bias[j]=.6*s.bias[j]+.4*sat(ext/kp,.24)*room;
                delta=ctrl[j]+s.bias[j]+sat(tau/kp,.08)-s.q[j+7];
            }
            c.g[t]=delta/scale(t)+.1*s.last[t];
            c.out[t]=clip(c.g[t]/1.125,c.lo[t],c.hi[t]);
        }
        for(int k=0;k<c.nt;++k) {
            int i=p.targets[k];
            auto &pt=p.pts[i];
            Vec jac{};
            if(t<3) jac=basis(t);
            else if(t<6) jac=cross(basis(t-3),sub(pt.fk,vec(s.q)));
            else if(chain[pt.link]&(1<<j)) {jac=fk.jac(j,pt.fk); active=true;}
            p.normal[i][t]=dot(jac,pt.axis[0])*pt.share;
            p.T[2*k][t]=dot(jac,pt.axis[1])*scale(t);
            p.T[2*k+1][t]=dot(jac,pt.axis[2])*scale(t);
        }
        bool response=false;
        for(int k=0;k<c.n;++k) {
            auto &pt=p.pts[p.positive[k]];
            double b=0.;
            if(pt.share>0.) {
                for(int l=0;l<c.nt;++l) {
                    int i=p.targets[l];
                    if(p.pts[i].link==pt.link) b+=p.normal[i][t];
                }
                b*= (t<6 ? 150. : 330.)*pt.share*scale(t);
            }
            p.B[k][t]=b;
            response|=b!=0.;
        }
        c.index[t]=track ? int(active) : int(response && lo!=hi);
    }
    sync();
}

inline double wrench(const Point &pt,int axis,int row,Vec com) {
    if(row<3) return pt.axis[axis][row];
    return cross(mul(sub(pt.pos,com),20.),pt.axis[axis])[row-3];
}

template<int M,int CAP>
int optimize(Problem<M> &v,Control &c,State &s,const Patch<CAP> &p,Vec com,double weight){
    int t=lane();
    if(t==0) {
        v.n=c.n; v.d=0; v.track=!s.latch;
        v.gamma=v.track ? .05/(max(1.,weight)*max(1.,weight)) : 1.;
        for(int j=0;j<N;++j) if(c.index[j]) c.index[v.d++]=j;
        v.d+=int(v.track);
    }
    sync();
    int d=v.d-int(v.track);
    if(d==0) return 0;
    if(t<v.d) {
        int a=t<d ? c.index[t] : 0;
        v.Q[t]=t<d ? -c.g[a] : 0.;
        v.u[t]=0.;
        if(t<d) {
            v.box[t].setup(-c.lo[a]); v.box[v.d+t].setup(c.hi[a]);
            v.e[t]=0.;
            for(int k=0;k<c.n;++k) v.e[t]-=p.B[k][a];
        } else {
            double margin=.2;
            for(int k=0;k<c.n;++k) margin-=p.pts[p.positive[k]].load;
            v.u[t]=max(0.,-margin)+.1;
            v.e[t]=1.;
            v.box[t].setup(v.u[t]); v.box[2*v.d-1].setup(v.u[t]+margin);
        }
    }
    for(int k=t;k<v.d*v.d;k+=32) {
        int i=k/v.d,j=k%v.d;
        double h=0.;
        if(v.track && i<d && j<d) {
            int a=c.index[i],b=c.index[j];
            for(int l=0;l<2*c.nt;++l) h+=p.T[l][a]*p.T[l][b];
        }
        v.P[i][j]=1000.*h+(i==j ? (i==d ? .001 : (v.track ? 1.125 : .25)) : 0.);
    }
    for(int k=t;k<c.n;k+=32) {
        auto &b=v.cone[k];
        auto &pt=p.pts[p.positive[k]];
        b.setup(.6*pt.load);
        b.z={1.,0.,0.}; b.ds={}; b.dz={};
        for(int j=0;j<v.d;++j) b.a[j]=j<d ? .6*p.B[k][c.index[j]] : 0.;
        for(int j=0;j<6;++j)
            for(int i=0;i<2;++i) b.E[i][j]=wrench(pt,i+1,j,com);
    }
    for(int k=t;k<6*(v.d+1);k+=32) {
        int i=k/(v.d+1),j=k%(v.d+1);
        double r=0.;
        for(int l=0;l<c.n;++l) {
            auto &pt=p.pts[p.positive[l]];
            double f=j==v.d ? pt.load : (j<d ? p.B[l][c.index[j]] : 0.);
            r+=wrench(pt,0,i,com)*f;
        }
        if(j==v.d) v.rhs[i]=r-(i==2 ? weight : 0.);
        else v.Nw[i][j]=r;
    }
    sync();
    int result=v.solve();
    if(result<0) return result;
    if(t<d) {
        int j=c.index[t];
        c.out[j]=clip(v.u[t],c.lo[j],c.hi[j]);
    }
    sync();
    bool valid=t>=d || isfinite(v.u[t]);
    for(int k=t;k<c.n;k+=32) {
        double f=p.pts[p.positive[k]].load;
        for(int i=0;i<d;++i) f+=p.B[k][c.index[i]]*c.out[c.index[i]];
        auto &b=v.cone[k];
        valid&=.6*f-hypot(b.s[1],b.s[2])>=-1.e-4;
    }
    if(!__all_sync(FULL,valid)) return -5;
    if(t==0 && c.n>=2) {
        double norm=0.;
        for(int i=0;i<6;++i) {
            double r=v.rhs[i];
            for(int j=0;j<d;++j) r+=v.Nw[i][j]*c.out[c.index[j]];
            for(int k=0;k<c.n;++k) {
                auto &b=v.cone[k];
                r+=b.E[0][i]*b.s[1]+b.E[1][i]*b.s[2];
            }
            norm+=r*r;
        }
        if(sqrt(norm)<.2*weight) s.latch=1.;
    }
    sync();
    return result;
}

extern "C" __global__ void initialize(
      const float *qpos,float *fkpos,State *state,const double *cal,int nq){
    int w=blockIdx.x,j=lane();
    if(j>=29) return;
    double x=qpos[w*nq+j];
    if(j>=7) x=clip(x,cal[j-7],cal[22+j-7]);
    state[w].q[j]=x;
    fkpos[w*nq+j]=float(x);
}

// All active contact rows are retained. A small pool of independent device
// workspaces handles patches too large for on-chip storage, striding by world.
// The allocation bound is the simulator's own per-world constraint capacity.
struct Large {
    Problem<CONTACT_CAPACITY> problem;
    Patch<CONTACT_CAPACITY> patch;
};
static_assert(sizeof(Large)<=32768+CONTACT_CAPACITY*1664);

template<int M,int CAP>
void update(Control &c,Problem<M> &v,Patch<CAP> &p,int w,
        State *states, int *stats,const int *counts,const int *ids,
        const int *kind,const int *body,const int *group,const int *chain,
        const int *finger,const double *cal,const double *weights,
        const float *qpos,const float *xyz,const float *axes,const int *geom,
        const int *address,const float *forces,const float *com,
        Sensor live,Sensor fk,float *fkpos,float *ctrl,float *pos,float *rot,
        int palm,int obj,int stride,int nf,int nq,int nbody,int nj) {
    int t=lane(), count=counts[w];
    stats+=w*6;
    if(t==0) { stats[0]++; stats[1]+=count>0; stats[2]=max(stats[2],count); }
    if(count>CAP) return;  // check() rejects an invalid constraint buffer.
    State &s=states[w];
    ctrl+=22*w; pos+=3*w; rot+=4*w;
    qpos+=nq*w; fkpos+=nq*w;
    for(int k=t;k<count;k+=32){
        // Restore simulator order after the parallel contact scatter.
        int i=ids[CONTACT_CAPACITY*w+k],rank=0;
        for(int l=0;l<count;++l) rank+=ids[CONTACT_CAPACITY*w+l]<i;
        Point &pt=p.pts[rank];
        int a=body[geom[2*i]],b=body[geom[2*i+1]];
        bool reverse=kind[b]==3;
        int h=reverse?b:a;
        pt.link=h; pt.group=group[h]; pt.target=kind[reverse?a:b]==2;
        int j=address[stride*i];
        double f=(j<nf) ? forces[w*nf+j] : -1.;
        if(j>=nf || !isfinite(f)) atomicOr(stats+4,1);
        pt.load=max(0.,f); pt.pos=vec(xyz+i*3);
        for(int r=0;r<3;++r)
            pt.axis[r]=mul(vec(axes+9*i+3*r),(reverse && r<2)?-1.:1.);
        Vec local=quat(live.quat+4*h).inv().rot(sub(pt.pos,vec(live.pos+h*3)));
        pt.fk=add(vec(fk.pos+h*3),quat(fk.quat+4*h).rot(local));
    }
    sync();
    adjust(c,s,p,count,live,fk,chain,finger,cal,palm,qpos,ctrl,pos,rot);
    if(c.nt && (!s.latch || c.n)) {
        int r=optimize(v,c,s,p,vec(com+3*(w*nbody+obj)),weights[w]);
        if(r<0) {
            if(t==0) stats[5]++;
            if(t<N) c.out[t]=0.;
        }
    }
    sync();
    if(t<N) s.last[t]=c.out[t];
    if(t==0){
        stats[3]+=s.latch!=0.;
        Quat q=(rotation(mul(vec(c.out+3),.03))*quat(s.q+3)).unit();
        s.q[3]=q.w;
        for(int j=0;j<3;++j) s.q[4+j]=q.v[j];
    }
    if(t<3) s.q[t]+=c.out[t]*.003;
    if(t>=7 && t<29) s.q[t]+=c.out[t-1]*.06;
    sync();
    if(t<29){
        float val=float(s.q[t]);
        if(!isfinite(val)) atomicOr(stats+4,4);
        fkpos[t]=val;
        if(t<3) pos[t]=val;
        else if(t<7) rot[t-3]=val;
        else ctrl[t-7]=val;
    }
}
static_assert(sizeof(Control)+sizeof(Problem<16>)<=40960);
static_assert(sizeof(Control)+sizeof(Problem<64>)<=65536);

#define ENTRY(NAME,M) \
extern "C" __global__ void NAME(const int *clock,const int *lengths, \
        State *states, Patch<MAX_POINTS> *patches, Large *large, int *stats,const int *counts,const int *ids, \
        const int *kind,const int *body,const int *group,const int *chain, \
        const int *finger,const double *cal,const double *weights, \
        const float *qpos,const float *xyz,const float *axes,const int *geom, \
        const int *address,const float *forces,const float *com, \
        const float *xpos,const float *xquat,const float *anchor,const float *axis, \
        const float *fpos,const float *fquat,const float *fanchor,const float *faxis, \
        float *fkpos,float *ctrl,float *pos,float *rot, \
        int palm,int obj,int stride,int nf,int nq,int nbody,int nj,int worlds) { \
    extern __shared__ __align__(16) char shared[]; \
    for(int w=blockIdx.x;w<worlds;w+=gridDim.x) { \
    int count=counts[w]; \
    if(*clock>=lengths[w] || (M<=64 && count>M) || (M==64 && count<=16) || (M>64 && count<=64)) continue; \
    int b=w*nbody,j=w*nj; \
    Sensor live{xpos+3*b,xquat+4*b,anchor+3*j,axis+3*j}; \
    Sensor fk{fpos+3*b,fquat+4*b,fanchor+3*j,faxis+3*j}; \
    constexpr int CAP=M>64?CONTACT_CAPACITY:MAX_POINTS; \
    Control &c=*reinterpret_cast<Control*>(shared); \
    Problem<M> *v; Patch<CAP> *p; \
    if constexpr (M>64) { \
        v=reinterpret_cast<Problem<M>*>(&large[blockIdx.x].problem); \
        p=reinterpret_cast<Patch<CAP>*>(&large[blockIdx.x].patch); \
    } else { \
        v=reinterpret_cast<Problem<M>*>(shared+sizeof(Control)); \
        p=reinterpret_cast<Patch<CAP>*>(&patches[w]); \
    } \
    update(c,*v,*p,w,states,stats,counts,ids,kind,body,group,chain, \
              finger,cal,weights,qpos,xyz,axes,geom,address,forces,com,live,fk, \
              fkpos,ctrl,pos,rot,palm,obj,stride,nf,nq,nbody,nj); \
    sync(); \
    } \
}
ENTRY(feedback,16)
ENTRY(wide_feedback,64)
ENTRY(large_feedback,CONTACT_CAPACITY)

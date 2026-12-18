// Shared Lorentz cone equations for the host and cooperative CUDA solvers.
// The enclosing translation unit provides Vec, abs, sqrt, min and max.
#pragma once
inline double dot(const Vec& a,const Vec& b) {return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
inline double det(const Vec& a) {return a[0]*a[0]-a[1]*a[1]-a[2]*a[2];}
inline double bound(const Vec& q,const Vec& v,double alpha) {
    const double a=det(v), b=q[0]*v[0]-q[1]*v[1]-q[2]*v[2], c=det(q);
    const double t0=q[0]+alpha*v[0];
    if (t0>0 && c+alpha*(2*b+alpha*a)>0) return alpha;
    const double delta=sqrt(max(0.,b*b-a*c));
    return min(alpha,b<0 ? c/(delta-b) : (-b-delta)/a);
}

struct ConeStep {
    Vec s,z{1.,0.,0.},ds{},dz{},v;

#ifdef DEXGRASP_CPU_CONE
    // Retain the calibrated host layout. The GPU stores these blocks separately.
    Row a{};
    Wrench E[2]{};
#endif
    double rp=0., beta, root, q, h1,h2, a11,a12,a22,elim1,elim2;
    void setup(double f) {
        s={max(.03,f),0.,0.};
        rp=f-s[0];
    }
    // Lorentz cone scaling D s = z, D = beta (2 vv^T - diag(1,-1,-1)).
    // a11,a12,a22 give the inverse of the tangential 2x2 block of D.
    // The remaining Schur coefficient along the normal is beta / q.
    bool scaling() {
        const double sd=det(s), zd=det(z);
        if (!(sd>0. && zd>0.)) return false;
        const double is=1./sqrt(sd), iz=1./sqrt(zd);
        double inv=1./sqrt(2.*(1.+dot(s,z)*is*iz));
        v={(z[0]*iz+s[0]*is)*inv,(z[1]*iz-s[1]*is)*inv,(z[2]*iz-s[2]*is)*inv};
        beta=is/iz;
        root=sqrt(beta);
        q=1.+2.*(v[1]*v[1]+v[2]*v[2]);
        double w=2.*v[0]/q;
        h1=w*v[1];
        h2=w*v[2];
        double invb=1./(q*beta);
        a11=invb*(1.+2.*v[2]*v[2]);
        a12=-invb*2.*v[1]*v[2];
        a22=invb*(1.+2.*v[1]*v[1]);
        return true;
    }
    Vec lorentz(const Vec& u, bool inverse) const {
        const double f=inverse ? 1./root : root;
        const double sign=inverse ? -1. : 1.;
        const double w=v[1]*u[1]+v[2]*u[2];
        const double b=sign*u[0]+w/(1.+v[0]);
        return {f*(v[0]*u[0]+sign*w),f*(u[1]+b*v[1]),f*(u[2]+b*v[2])};
    }
    // Centering plus Mehrotra correction in the scaled Jordan algebra.
    // Solve lambda o y = corr*e - ds_bar o dz_bar, lambda = sqrt(D) s.
    Vec correction(double corr) const {
        if (!corr) return {0.,0.,0.};
        const Vec l=lorentz(s,false), a=lorentz(ds,false), b=lorentz(dz,true);
        const Vec rhs{corr-dot(a,b),-a[0]*b[1]-b[0]*a[1],-a[0]*b[2]-b[0]*a[2]};
        const double t0=(l[0]*rhs[0]-l[1]*rhs[1]-l[2]*rhs[2])/(beta*det(s));
        const Vec y{t0,(rhs[1]-t0*l[1])/l[0],(rhs[2]-t0*l[2])/l[0]};
        return lorentz(y,false);
    }
    Vec C;
    void predict(double corr) {
        C=correction(corr);
        C[0]-=beta*q*rp;
        C[1]-=2.*beta*v[0]*v[1]*rp;
        C[2]-=2.*beta*v[0]*v[2]*rp;
        elim1=a11*C[1]+a12*C[2];
        elim2=a12*C[1]+a22*C[2];
    }
};

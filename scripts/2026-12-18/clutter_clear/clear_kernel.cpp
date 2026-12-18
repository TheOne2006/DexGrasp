// MuJoCo 4.1.0. Helpers and C-torque audit come directly from the G2 eval100 source.
#include "replay_c.cpp"
#include <vector>

static void command(mjData* d,const double* x) {
    mju_copy3(d->mocap_pos,x);
    mju_copy4(d->mocap_quat,x+3);
    mju_copy(d->ctrl,x+7,22);
}

static bool healthy(const mjModel* m,const mjData* d) {
    if (bad(m,d)) return false;
    for (int i=0;i<m->nv;i++)
        if (!std::isfinite(d->qvel[i]) || !std::isfinite(d->qacc[i])) return false;
    return true;
}

// Per-slot columns: squeeze contacts, max relative translation / angle, last-8
// held frames, terminal links / environment contact / lift / clearance, qualifies.
extern "C" int clear_lift(const mjModel* m,mjData* d,const int* cls,const unsigned char* active,
                         int intended,const double* cmd,int frames,int approach,int squeeze,
                         double rim,const double* vertices,const int* offsets,
                         double* metrics,double* trace,int* written,int* picked) {
    const int n=(m->nq-29)/7;
    if(n<1 || intended<0 || intended>=n || !active[intended] || frames<=squeeze || squeeze<=approach)
        return bad_state;
    std::vector<double> initial(n),ref(7*n);
    const double* poses=d->qpos+29;
    for(int j=0;j<n;j++) initial[j]=poses[7*j+2];
    auto record=[&](int f) { mju_copy(trace+f*m->nq,d->qpos,m->nq); *written=f+1; };
    clear_audit();
    record(0);
    if(!healthy(m,d) || !audit_forces(m,d,cmd+7,0)) return bad_state;
    Touch first=inspect(m,d,cls,intended+1);
    if(first.self>.004) return 11;
    if(std::max({first.bin,first.other,first.target})>1e-5) return entry_blocked;
    for(int f=1;f<frames;f++) {
        const double* x=cmd+29*f;
        command(d,x);
        int safety=pass;
        for(int sub=0;sub<5;sub++) {
            mj_step(m,d);
            if(!healthy(m,d) || !audit_forces(m,d,x+7,0)) return bad_state;
            auto t=inspect(m,d,cls,intended+1);
            if(t.self>.004) safety=11;
            else if(t.bin>.003 && safety==pass) safety=bin_contact;
            else if(t.other>.005 && safety==pass) safety=neighbor;
            else if(f<=approach && t.target>.004 && safety==pass) safety=entry_blocked;
            else if(t.target>.009 && safety==pass) safety=hand_target_overlap;
        }
        record(f);
        if(safety!=pass) return safety;
        if(f<squeeze) continue;
        int raised=0;
        for(int j=0;j<n;j++) if(active[j]) {
            const double* p=poses+7*j;
            double* z=metrics+9*j;
            if(f==squeeze) {
                relative(d->qpos,p,ref.data()+7*j);
                z[0]=inspect(m,d,cls,j+1).fingers;
            } else {
                double cur[7]; relative(d->qpos,p,cur);
                z[1]=max(z[1],mju_dist3(cur,ref.data()+7*j));
                z[2]=max(z[2],deg(cur+3,ref.data()+7*j+3));
                if(p[2]>max(rim+.025,initial[j]+.070)) raised++;
                if(f>=frames-8) {
                    auto contact=inspect(m,d,cls,j+1);
                    z[3]+=(contact.fingers>=2 && !contact.in_bin);
                }
            }
        }
        if(raised>=2) return double_pick;
        // Failure of a single intended slot never masks another slot's grip.
        bool possible=false,had_contact=false;
        for(int j=0;j<n;j++) if(active[j]){
            double* z=metrics+9*j;
            if(z[0]>0) {
                had_contact=true;
                if(z[1]<.050 && z[2]<15.) possible=true;
            }
        }
        if(!possible) return had_contact ? slip : miss;
    }
    mj_forward(m,d);
    if(!healthy(m,d) || !audit_forces(m,d,cmd+29*(frames-1)+7,0)) return bad_state;
    int good=0;
    bool clear_candidate=false;
    for(int j=0;j<n;j++) if(active[j]){
        double* z=metrics+9*j;
        const double* p=poses+7*j;
        auto contact=inspect(m,d,cls,j+1);
        z[4]=contact.fingers; z[5]=contact.in_bin; z[6]=p[2]-initial[j];
        z[7]=minz(p,vertices+3*offsets[j],offsets[j+1]-offsets[j])-rim;
        const bool clear=(z[0]>0 && z[1]<.050 && z[2]<15. && !contact.in_bin && z[6]>=.080 && z[7]>=.010);
        clear_candidate|=clear;
        if(clear && z[3]>=6 && z[4]>=2){z[8]=1;*picked=j;good++;}
    }
    if(good>1) return double_pick;
    if(good==1) return pass;
    return clear_candidate ? lost : not_clear;
}

// Marks a numeric/protocol failure immediately, before any later auto-reset can clear it.
extern "C" int clear_advance(const mjModel* m,mjData* d,const double* cmd,int ticks,int phase) {
    command(d,cmd);
    for(int i=0;i<ticks;i++) {
        mj_step(m,d);
        if(!healthy(m,d) || !audit_forces(m,d,cmd+7,phase)) return 1;
    }
    return 0;
}

#include "old_lift.inc"

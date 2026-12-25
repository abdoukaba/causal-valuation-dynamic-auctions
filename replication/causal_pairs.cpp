// Coupled tagged-campaign experiment. Driver: python causal_market.py
// C++17. NumPy supplies contiguous native double arrays.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
using namespace std;
constexpr int T=24,B=17,P=41,A=9;
static double pol[T][B][P][A], ell[T][2][A][A+1], gain[T][2][2][B][P];
static mt19937_64 generator;
double u(){return (generator()>>11)*0x1.0p-53;}
double waiting(){return -log1p(-u());}
struct State{int s,b;double p;};
struct Sale{int winner,cost;};
int cell(double x){return min(T-1,int(T*x));}
int bid(int t,const State& i,double un){
    double z=i.p*(P-1);int l=min(int(z),P-2);double w=z-l;
    const auto& c=pol[t][i.b];
    for(int a=0;a<min(A-1,i.b);++a)
        if(un < (1-w)*c[l][a]+w*c[l+1][a]) return a;
    return min(A-1,i.b);
}
bool second;
Sale settle(const State& i,int a,const State& j,int b,double tie){
    if(a+b==0) return {-1,0};
    int x=a?a+4*i.s:-1, y=b?b+4*j.s:-1;
    bool left=x>y||(x==y&&tie<.5);
    int cost=left?a:b;
    if(second) cost=max(0,left?y-4*i.s:x-4*j.s);
    assert(cost>=0 && cost<=(left?a:b));
    return {int(!left),cost};
}
void update(int t,State& i,int a,int mark){
    assert(i.b>=a && mark<=a+1);
    i.b-=max(mark-1,0);
    double l=i.p*ell[t][1][a][mark],d=l+(1-i.p)*ell[t][0][a][mark];
    assert(d>0);i.p=l/d;assert(i.p>=0 && i.p<=1);
}
void pair_event(int t,State& i,State& j,double x,double y,double tie){
    int a=bid(t,i,x),b=bid(t,j,y);
    Sale o=settle(i,a,j,b,tie);
    update(t,i,a,o.winner==0?1+o.cost:0);
    update(t,j,b,o.winner==1?1+o.cost:0);
}
double evaluate(int t,int s,const State& j){
    double z=j.p*(P-1);int l=min(int(z),P-2);double w=z-l;
    auto& g=gain[t][s][j.s][j.b];return (1-w)*g[l]+w*g[l+1];
}
double obs(Sale o,int s,int rival,double noise){
    return double(noise<.10+(o.winner==0?(.12+.13*s+.35*.025*rival):0))
           -(o.winner==0?.025*o.cost:0.);
}
constexpr int L=10;
using row=array<double,L>;
row experiment(int n,vector<State>& env,vector<State>& alt){
    // n = N-1 nonfocal campaigns. First and second focal times have rate 1.
    double t1=waiting(); if(t1>=1) return {};
    double t2=t1+waiting();
    int s=int(u()<.5); State focal={s,B-1,.5},inactive=focal;
    for(auto& j:env) j={int(u()<.5),B-1,.5};
    // All nonfocal unordered pairs have rate 1/n. Stop at each focal event.
    auto advance=[&](double start,double end,bool coupled){
        if(n==1) return;
        for(double x=start+2*waiting()/(n-1);x<end;x+=2*waiting()/(n-1)){
            int i=int(n*u()),j=int((n-1)*u());j+=(j>=i);
            double ua=u(),ub=u(),tie=u();
            pair_event(cell(x),env[i],env[j],ua,ub,tie);
            if(coupled) pair_event(cell(x),alt[i],alt[j],ua,ub,tie);
        }
    };
    advance(0,t1,false);
    int t=cell(t1),j=int(n*u()),b=bid(t,env[j],u());
    bool offered=u()<.5;double tie=u();
    // env has initial bid .10, alt has initial abstention. Keep the assigned
    // world's observation only. The other world supplies an oracle diagnostic.
    Sale x=settle(focal,4,env[j],b,tie),y=settle(inactive,0,env[j],b,tie);
    double true1=(x.winner==0)*(.12+.13*s+.35*.025*b-.025*x.cost);
    double a=offered?1:-1,z=obs(offered?x:y,s,b,u());
    double direct=2*a*z,naive=2*offered*(x.winner==0)*z;
    double spill=0,ipw2=0,nochange=0;int second_arrival=(t2<1);
    if(second_arrival){
        alt=env;
        update(t,env[j],b,x.winner==1?1+x.cost:0);
        update(t,alt[j],b,y.winner==1?1+y.cost:0);
        update(t,focal,4,x.winner==0?1+x.cost:0);
        update(t,inactive,0,0);
        advance(t1,t2,true);
        t=cell(t2);
        // Integrate over the second match, rival bid and tie. Focal .10 is
        // feasible in both arms and hence independent of the first payment.
        for(int k=0;k<n;++k) if(env[k].b!=alt[k].b || env[k].p!=alt[k].p)
            spill+=evaluate(t,s,env[k])-evaluate(t,s,alt[k]);
        spill/=n;
        j=int(n*u());State& other=offered?env[j]:alt[j];
        State& i=offered?focal:inactive;
        bool repeat=u()<.5;int act=repeat?4:0;
        b=bid(t,other,u());assert(i.b>=4);
        Sale sale=settle(i,act,other,b,u());
        ipw2=4*a*(repeat?1:-1)*obs(sale,s,b,u());
        update(t,i,act,sale.winner==0?1+sale.cost:0);
        update(t,other,b,sale.winner==1?1+sale.cost:0);
        nochange=(spill==0);
    }
    return {1.,double(offered),double(second_arrival),true1,direct,naive,
            .1*(x.winner==0),spill,ipw2,nochange};
}
int main(int argc,char** argv){
    assert(argc==7);
    ifstream f(argv[1],ios::binary);
    for(auto [ptr,bytes]:vector<pair<void*,size_t>>{{pol,sizeof pol},{ell,sizeof ell},{gain,sizeof gain}})
        f.read(reinterpret_cast<char*>(ptr),bytes);
    assert(f && f.peek()==EOF);
    int n=atoi(argv[2])-1,blocks=atoi(argv[3]),per_block=atoi(argv[4]);
    assert(n>=1&&blocks>1&&per_block>0);second=atoi(argv[5]);generator.seed(stoull(argv[6]));
    vector<State> env(n),alt(n);
    cout<<setprecision(17);
    for(int k=0;k<blocks;k++){
        row tot{};
        for(int r=0;r<per_block;r++){
            row val=experiment(n,env,alt);
            for(int j=0;j<L;j++)tot[j]+=val[j];
        }
        for(int j=0;j<L;j++) cout<<tot[j]/per_block<<(j==L-1?'\n':' ');
    }
}

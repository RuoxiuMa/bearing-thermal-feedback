using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using static System.Math;
using System.Text.Json;
namespace ForsterDynamics {
// 向量、双带引导、兜孔与六自由度方程，按试件实例分配状态。
// 内部顺序(轴向,横向1,横向2)对应全局(z,x,y)。SI。
public struct V3 {
 public double x,y,z;
 public V3(double x,double y,double z){this.x=x;this.y=y;this.z=z;}
 public V3(double[] a,int i){x=a[i];y=a[i+1];z=a[i+2];}
 public void Put(double[] a,int i){a[i]=x;a[i+1]=y;a[i+2]=z;}
 public static V3 operator +(V3 a,V3 b)=>new V3(a.x+b.x,a.y+b.y,a.z+b.z);
 public static V3 operator -(V3 a,V3 b)=>new V3(a.x-b.x,a.y-b.y,a.z-b.z);
 public static V3 operator *(double s,V3 a)=>new V3(s*a.x,s*a.y,s*a.z);
 public static double operator *(V3 a,V3 b)=>a.x*b.x+a.y*b.y+a.z*b.z;
 public static V3 operator ^(V3 a,V3 b)=>new V3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
 public double len()=>Sqrt(this*this);
 public V3 tangent()=>new V3(0,-z,y);
}

public sealed class Parameters {
 public int balls, steps, skip, sectors;
 public double dt, R, rm, wi, mb, jb, mc, jc, jt, kp, cp, gap, fmu, rough, starve;
 public double pocketViscosity, eta, rg, gg, arm, band, sig, fr, reducedGuide, reducedPocket, pressureVisc;
 public double coreOmega,cageK;
 public double dragArea, rePerSpeed, spinDrag, swirl, alpha, damp;
 public double[] feed, C, D, origin, state, quad;
 public double[][] hertz;
 public double[][][] atlas;
 public double[][] scales;
 public double[] reservoir;
 public bool fixedGuideMu;
 public double[][][] patch;
}
public class Solver {
 readonly int Z, Base, N, skip;
 const int L=118,H=14;
 Parameters p;
 double R,rm,wi,mb,jb,mc,jc,jt,kp,cp,gap,fmu,rough,starve,alpha,dt;
 double etaPocket,etaGuide,rg,gg,band,arm,limit=0.02;
 double[] C,D,state,snap,details,peak,contacts,pre,mid;
 double[] sum=new double[L],block=new double[L];

 V3 ex=new V3(1,0,0);
 V3[] O,axes;
 double[][] tbl;
 double maxpenetration=0;

 double stepMin;
 // 观测块 sum 的索引（输出为每记录间隔的 RK 加权时间均值）
 // 0..9 十项损失；10,28,53 法向功；12..14 外功；17..21 内圈受载
 // 22,23 引导与兜孔轴矩；24,26 架速与公转；30..35 滑移与载荷
 // 36..39 两滚道公转、自转矩；54..61 峰压、半轴与角度；66..70 惯性校核
 // 78..79 压差流功，80..81 P3油携热，82..83 非中心区权重，84..85 高速外推权重
 // 71..77 双带引导量。state 每球依次 P,V,W，末尾 12 个保持架变量。


 double[] impulse,stageWrench;

 Solver(Parameters input){
   p=input;Z=p.balls;Base=9*Z;N=Base+12;skip=p.skip;
   R=p.R;rm=p.rm;wi=p.wi;mb=p.mb;jb=p.jb;mc=p.mc;jc=p.jc;jt=p.jt;
   kp=p.kp;cp=p.cp;gap=p.gap;fmu=p.fmu;rough=p.rough;starve=p.starve;
   etaPocket=p.pocketViscosity;etaGuide=p.eta;rg=p.rg;gg=p.gg;arm=p.arm;band=p.band;
   alpha=p.alpha;dt=p.dt;C=p.C;D=p.D;state=p.state;tbl=p.hertz;
   O=new[]{p.origin[0]*ex,p.origin[1]*ex};axes=new[]{ex,ex};
   if(state.Length!=N||p.steps%skip!=0||p.quad.Length%3!=0||p.sectors<16||
      p.steps<1||skip<1||dt<=0||gg<=0||Z<3||p.feed.Length!=2)throw new ArgumentException("input");
   pre=new double[N];mid=new double[N];snap=new double[Z*H];details=new double[2*Z*15];
   peak=new double[Z];contacts=new double[Z*4];
   stageWrench=new double[6*(Z+1)];impulse=new double[stageWrench.Length];
   Prepare295();
 }
 // 保持架局部索引 8,9 为轴线分量，10,11 为横向角动量分量。
 V3 CageAxis(double[] a){
  double y=a[Base+8],z=a[Base+9],r=y*y+z*z;
  if(r>.01)throw new Exception("tilt outside guide geometry");
  return new V3(Sqrt(1-r),y,z);
 }
 V3 TransverseH(double[] a,V3 b){return new V3(-(a[Base+10]*b.y+a[Base+11]*b.z)/b.x,a[Base+10],a[Base+11]);}

 // 单元关系 f = -k(v,p,h,T) v 已由 TEHL 解压缩成八个空间矩。
 // 根据实际速度重组力和力矩，保证任一非负权重插值仍耗散。
 void Traction(int j,double Q,double U,double vx,double vy,double wx,double wy,double spin,double cs,
           out double Fx,out double Fy,out double M,out double Tx,out double Ty,out double roll,out double oil){
    var knots=p.atlas[j];
    var scales=p.scales[j];
    Span<double> arg=stackalloc double[8]{Q,U,vx,vy,wx,wy,spin,cs};
    Span<double> a=stackalloc double[10];
    // 中心附近在八维单纯形中作凸插值。过渡段以离散启动轨迹补点。
    var center=knots[0];
    Span<double> offset=stackalloc double[8];
    double norm=0;
    for(int k=0;k<8;k++){
       offset[k]=(arg[k]-center[k])/scales[k];
       norm+=Abs(offset[k]);
    }
    var patch=p.patch[j];
    // 由正交投影与九点表计算双二次修正，中心余量严格为零。
    bool active=patch.Length>0;
    double mix=active?Min(1,Max(0,2*(norm-1.25))):Min(1,Max(0,5*(norm-.8)));
    a.Clear();
    if(mix<1){
      for(int k=0;k<10;k++)a[k]=(1-norm)*center[8+k];
      for(int i=0;i<8;i++){
         var pt=knots[1+i+(offset[i]<0?8:0)];
         for(int k=0;k<10;k++)a[k]+=Abs(offset[i])*pt[8+k];
      }
      if(active){
          if(patch.Length!=10)throw new Exception("二维表尺寸不一致");
          double u=0,v=0;
          for(int i=0;i<8;i++){u+=patch[0][i]*offset[i];v+=patch[1][i]*offset[i];}
          u=Max(-1,Min(1,u));v=Max(-1,Min(1,v));
          for(int k=0;k<10;k++){
            a[k]+=u*(patch[2][k]+u*patch[3][k])+v*(patch[4][k]+v*patch[5][k])
               +u*v*(patch[6][k]+u*patch[7][k]+v*(patch[8][k]+u*patch[9][k]));
          }
      }
    }
    if(mix>0){
      Span<double> temp=stackalloc double[10];
      temp.Clear();
      double total=0;
      for(int i=0;i<knots.Length;i++){
        var point=knots[i];
        double distance=0;
        for(int k=0;k<8;k++){
          double d=(arg[k]-point[k])/scales[k]; distance+=d*d;
        }
        double w=1/(1e-20+distance*distance);
        total+=w;
        for(int k=0;k<10;k++) temp[k]+=w*point[8+k];
      }
      for(int k=0;k<10;k++)a[k]=(1-mix)*a[k]+mix*temp[k]/total;
    }
    if(!(a[8]>=0 && a[9]>=0 && a[9]<=1))throw new Exception("响应面越界");
    double K=Q*a[0],H=Q*a[1],HH=Q*a[2],X=Q*a[3],Y=Q*a[4],HX=Q*a[5],HY=Q*a[6],RR=Q*a[7];
    Fx=-(K*vx+H*wx-Y*spin);
    Fy=-(K*vy+H*wy+X*spin);
    Ty=-(H*vx+HH*wx-HY*spin);
    Tx=H*vy+HH*wy+HX*spin;
    M=Y*vx-X*vy+HY*wx-HX*wy-RR*spin;
    roll=a[8]*Abs(U);
    oil=a[9];
    sum[82+j]+=norm>.8?1.0/Z:0;
    sum[84+j]+=Abs(U)>30?1.0/Z:0;
 }
 void Race(int j,V3 P,V3 V,V3 W,double om,int i,ref V3 F,ref V3 T,bool store){
  V3 d=P-O[j],axis=axes[j],rho=d-(d*axis)*axis;
  double len=rho.len();V3 u=(1/len)*rho,di=C[j]*u-d;
  double dist=di.len(),h=dist-D[j]; V3 n=(1/dist)*di;
  double cs=Min(1,Abs(u*n));
  double ix=cs*1024; int l=Min(1023,(int)ix);double b=ix-l;int m=3*l;
  double[] a=tbl[j];double stiff=a[m]+b*(a[m+3]-a[m]);
  double vN=V*n,rt=Sqrt(Max(0,h)),Qe=stiff*rt*rt*rt,Q=Max(0,Qe-p.damp*Sqrt(1.5*mb*stiff*rt)*vN);
  if(store){contacts[4*i+2*j]=h;contacts[4*i+2*j+1]=Q;}
  V3 ep=axis^u,eq=n^ep;
  V3 ring=(j==0?wi:0)*axis,rvel=ring^(d-R*n),vw=V-R*(W^n);
  V3 slip=vw-rvel,dw=W-ring;
  double vx=slip*ep,vy=slip*eq,geo=.5-R*(C[j]/len-1)/dist;
  double U=.5*((vw+rvel)*ep)+(R*(C[j]/len-1)/dist-1)*(V*ep);
  double s=dw*n,wx=dw*eq,wy=-(dw*ep),A=0,B=0,pk=0;
  if(Q>0){
   pk=(a[m+1]+b*(a[m+4]-a[m+1]))*Cbrt(Q);double ratio=a[m+2]+b*(a[m+5]-a[m+2]);
   A=Sqrt(1.5*ratio*Q/PI/pk);B=A/ratio;
  }
  double Fx=0,Fy=0,M=0,Tx=0,Ty=0;
  double roll=0,oil=0;

   if(Q>0)Traction(j,Q,U,vx,vy,wx,wy,s,cs,out Fx,out Fy,out M,out Tx,out Ty,out roll,out oil);
   if(Q>0 && rkIndex>=0)Observe(j,i,Q,U,vx,vy,wx,wy,s,cs);
   sum[54+j]+=pk/Z;
   sum[56+j]+=A/Z;
   sum[58+j]+=B/Z;
   sum[60+j]+=Atan2(j==0?n.x:-n.x,j==0?u*n:-(u*n))/Z;
   sum[62+j]+=Q*(Abs(U));
   sum[64+j]+=Q;
  if(Abs(U)<1e-4)throw new Exception("zero rolling");
  double hh=.1875*alpha*Q*B/R*Abs(om)*rm,J=(hh+roll)/U;
  V3 ft=Fx*ep+Fy*eq,ff=Q*n+ft+(J*geo)*ep;
  V3 tt=(-R*n^ft)+M*n+Tx*ep+(Ty+.5*R*J)*eq;
  F+=ff;T+=tt;

  double pd=-(Fx*vx+Fy*vy-Tx*wy+Ty*wx),ps=-s*M;
  sum[78+j]+=roll;sum[80+j]+=oil*(pd+ps+roll);
  sum[j]+=hh;sum[j+2]+=pd;sum[j+4]+=ps;
  sum[10]-=Q*vN;sum[11]-=(Q-Qe)*vN;
  if(j==0){
   V3 mt=(d^ff)+tt;sum[12]+=wi*(axis*mt);
   V3 tilt=mt-(mt*axis)*axis;
   sum[17]+=ff.x;sum[18]+=ff.y;sum[19]+=ff.z;sum[20]+=tilt.y;sum[21]+=tilt.z;
  }
  double sv=Sqrt(vx*vx+vy*vy);
  sum[30+j]+=sv/Z;sum[32+j]+=Q/Z;sum[34+j]+=Abs(vx)/Z;
  sum[36+j]+=(P^ff).x;sum[38+j]+=tt.x;
  if(store){
   int k=(2*i+j)*15;
   details[k]=Q;details[k+1]=U;details[k+2]=vx;details[k+3]=vy;details[k+4]=wx;
   details[k+5]=wy;details[k+6]=s;details[k+7]=cs;details[k+8]=Fx;details[k+9]=Fy;
   details[k+10]=M;details[k+11]=Tx;details[k+12]=Ty;details[k+13]=roll;details[k+14]=oil;
   int loc=i*H+1+5*j;snap[loc]=A;snap[loc+1]=B;snap[loc+2]=cs;snap[loc+3]=Q;snap[loc+4]=sv;

  }
 }
 // 第295组，短轴承、随平均壁速移动的有限体积。m为每单位投影面积上的液体体积(m)。

 int sectors,mode295;
 double phi295,return295,initial295,advance295;
 double[] cs295,sn295,oil295,dh295,filmStats295=new double[32];
 double[] bank295=new double[2];
 V3 ty295,tz295;
 // 296: implicit midpoint impulse correction, velocities (v,L*w). RK predictor uses previous wrench.
 V3 prevF,prevM;
 readonly double[] mat=new double[36],rhs=new double[6],rowR=new double[6],rowT=new double[6],rowW=new double[6],diag=new double[14];
 readonly double[] gt=new double[601];
 double sig296,fr296,scale296,Krr,Ktt,Krt,Kw,gr,gtan,gload,sect296,phase296,coef296;
 int ports296;

 void Prep296(){
    sig296=p.sig;fr296=p.fr;ports296=0;sect296=0;coef296=1;
    scale296=Sqrt(jt/mc);
    // Greenwood-Tripp, F_2.5; E*=1/Σ[(1-ν²)/E], η_s R_s σ and σ/R_s prescribed.
    double E=p.reducedGuide;
    for(int i=0;i<=600;i++){
      double z=i*.01;
      for(int j=0;j<500;j++){
        double x=(j+.5)*.02;
        gt[i]+=.02*Pow(x,2.5)*Exp(-.5*(x+z)*(x+z))/Sqrt(2*PI);
      }
      gt[i]*=coef296*16*Sqrt(2)*PI/15*E*.05*.05*.1;
    }
 }
 void outer296(double[] a,double[] b,double v){
    for(int i=0;i<6;i++){double q=v*a[i];for(int j=0;j<=i;j++)mat[i*6+j]+=q*b[j];}
 }
 void Deriv296(V3 er,V3 et,V3 axis,V3 lev,double len){
    er.Put(rowR,0);((1/scale296)*(lev^er)).Put(rowR,3);
    et.Put(rowT,0);((1/scale296)*((lev^et)-(.5*len)*axis)).Put(rowT,3);
    ((1/scale296)*axis).Put(rowW,3);
    outer296(rowR,rowR,Krr);outer296(rowT,rowT,Ktt);
    outer296(rowR,rowT,Krt);outer296(rowT,rowR,Krt);outer296(rowW,rowW,Kw);
 }
 void Linear296(){
    for(int i=0;i<6;i++){
      for(int j=0;j<=i;j++){
        double v=mat[i*6+j];for(int k=0;k<j;k++)v-=mat[i*6+k]*mat[j*6+k];
        mat[i*6+j]=i==j?Sqrt(v):v/mat[j*6+j];
        if(j<i)rhs[i]-=mat[i*6+j]*rhs[j];
      }
      rhs[i]/=mat[i*6+i];
    }
    for(int i=5;i>=0;i--){for(int j=i+1;j<6;j++)rhs[i]-=mat[j*6+i]*rhs[j];rhs[i]/=mat[7*i];}
 }
 void Correct296(){
    int b=Base;
    for(int j=b;j<N;j++)mid[j]=.5*(state[j]+pre[j]);
    V3 pole=CageAxis(mid),pos=new V3(mid[b+2],mid[b+4],mid[b+5]);
    V3 v0=new V3(mid[b+3],mid[b+6],mid[b+7]),w0=mid[b+1]*pole+(1/jt)*TransverseH(mid,pole);
    V3 v=v0,w=w0;
    double l=scale296,dt2=.5*dt;
    for(int it=1;it<=30;it++){
      Array.Clear(sum);Array.Clear(diag);Array.Clear(mat);
      V3 F=new V3(),M=new V3();advance295=0;
      Guide(pos,v,pole,w,ref F,ref M);
      V3 df=F-prevF,dm=M-prevM,vdel=v-v0,wdel=w-w0;
      V3 fv=df-(mc/dt2)*vdel,fw=dm-(1/dt2)*(jt*wdel+((jc-jt)*(wdel*pole))*pole);
      double err=Max(fv.len(),fw.len()/l);
      if(err<1e-7+1e-10*(F.len()+M.len()/l)){
        diag[0]=it;diag[1]=err;diag[8]=F.len();diag[9]=M.len();
        V3 dv=(dt/mc)*df;double dw=dt*(dm*pole)/jc;
        V3 add=dt*(dm-(dm*pole)*pole),dp=(dt2/jt)*(add^pole);
        state[b]+=dt2*dw;state[b+1]+=dw;
        state[b+2]+=dt2*dv.x;state[b+4]+=dt2*dv.y;state[b+5]+=dt2*dv.z;
        state[b+3]+=dv.x;state[b+6]+=dv.y;state[b+7]+=dv.z;
        state[b+8]+=dp.y;state[b+9]+=dp.z;state[b+10]+=add.y;state[b+11]+=add.z;
        diag[10]=dt2*dv.len()/2+dt2*arm*add.len()/(2*jt);
        diag[11]=sum[13]-(F*v+M*w)-sum[7]-sum[53];

        prevF=F;prevM=M;
        F.Put(impulseCorrection,0); M.Put(impulseCorrection,3);

        for(int k=0;k<L;k++)block[k]+=sum[k]/skip;
        return;
      }
      fv.Put(rhs,0);((1/l)*fw).Put(rhs,3);
      for(int i=0;i<6;i++)mat[7*i]+=mc/dt2;
      pole.Put(rowW,3);outer296(rowW,rowW,(jc-jt)/(l*l*dt2));
      Linear296();
      v+=new V3(rhs,0);w+=(1/l)*new V3(rhs,3);
    }
    throw new Exception("guide Newton failed: "+stepMin);
 }

 readonly double[] impulseCorrection=new double[6];
 void Prepare295(){
    sectors=p.sectors;mode295=0;return295=0;initial295=1;Prep296();
    cs295=new double[sectors];sn295=new double[sectors];oil295=new double[2*sectors];
    dh295=new double[2*sectors];
    for(int i=0;i<sectors;i++)(sn295[i],cs295[i])=SinCos(2*PI*(i+.5)/sectors);
    V3 a=axes[0];V3 v=new V3(0,1,0)-a.y*a;ty295=(1/v.len())*v;tz295=a^ty295;
    Project295(true);
    for(int k=0;k<2;k++)filmT[k]=p.reservoir[4+k];
 }
 // 仅在接受整步位姿后更新一次。两带各自收集，回流在下一步送回本带。
 // 进油、通过、溢流分开。机械评价采用步首黏度，焓、排油温度和壁面热流后向隐式。
 readonly double[] filmT=new double[2];
 double FilmMu(double t){
    if(p.fixedGuideMu)return p.eta;
    double nu=Pow(10,Pow(10,9.102-3.586*Log10(273.15+t)))-.7;
    double mu=(1009-.7296*t)*nu*1e-6;
    if(!(mu>0))throw new ArithmeticException("引导油黏度失效");
    return mu;
 }
 static double DH(double a,double b)=>(a-b)*(1763.2+1.20855*(a+b));
 void UpdateHeat(int k){
    double[] c=p.reservoir;
    int i=16*k;
    double tin=c[k],tw=c[2]+c[3],t=filmT[k],rho=c[6+k],g=2*c[8]*sum[88+k];
    double U=rg*(wi-p.coreOmega),jet=.5*U*U;
    double m=filmStats295[i]*rho,drain=filmStats295[i+2]*rho,spare=filmStats295[i+3]*rho;
    double take=filmStats295[i+6]*rho,flow=p.feed[k]*rho,dm=filmStats295[i+7]*rho;
    double rate=m/dt+drain,heat=sum[90+k];
    // (M_new / dt + drain) [h(T_new) - h(T_old)] = take [h_feed - h(T_old)] + heat + wall
    double rhs=take*(jet-DH(t,tin))+heat+g*(tw-2*t);
    double a=1.20855*rate,b=(1763.2+2.4171*t)*rate+2*g;
    double u=t+2*rhs/(b+Sqrt(b*b+4*a*rhs));
    double flux=drain*DH(u,tin)+spare*jet,storage=m/dt*DH(u,t)+dm*DH(t,tin);
    double res=heat+g*(tw-2*u)+flow*jet-flux-storage;
    if(!(Abs(res)<1e-5 && Abs(flow-spare-take)<1e-9 && Abs(take-drain-dm)<1e-9))
       throw new ArithmeticException("引导膜热容或流量守恒失效 "+res);
    int o=94+12*k;
    block[o]+=m/skip; block[o+1]+=take/skip; block[o+2]+=spare/skip; block[o+3]+=drain/skip;
    block[o+4]+=dm/skip; block[o+5]+=u/skip; block[o+6]+=g*u/skip;
    block[o+7]+=flux/skip;block[o+8]+=storage/skip;block[o+9]+=Abs(res)/skip;
    block[o+10]+=FilmMu(t)/skip;block[o+11]+=g*FilmMu(t)/skip;
    filmT[k]=u;
 }
 void Project295(bool init){
    V3 pole=CageAxis(state);
    V3 pos=new V3(state[Base+2],state[Base+4],state[Base+5])-O[0];
    double area=rg*band*2*PI/sectors;
    if(!init){phi295+=advance295;phase296+=wi*dt;}
    advance295=0;
    (double sn,double cs)=SinCos(phi295);
    for(int k=0;k<2;k++){
      V3 r=pos+((2*k-1)*arm)*pole;
      double a=r*ty295,b=r*tz295;
      double py=a*cs+b*sn,pz=b*cs-a*sn;
      if(Sqrt(py*py+pz*pz)>=gg)throw new Exception("引导面间隙非正，需要混合接触");
      double feed295=this.p.feed[k]; double inOil=feed295*dt+bank295[k],dep=inOil/(area*sectors);
      double before=0,after=0,leak=0,spare=0,accept=0,full=0,deficit=0;
      int i=k*sectors;
      for(int j=0;j<sectors;j++){
        double h=gg+py*cs295[j]+pz*sn295[j];int idx=i+j;
        if(init){oil295[idx]=h*initial295;dh295[idx]=h-oil295[idx];continue;}
        double old=oil295[idx],drain=Max(0,old-h),space=Max(0,h-old);
        before+=old;leak+=drain;deficit+=space;
        dh295[idx]=space;oil295[idx]=Min(h,old);
      }
      if(init)continue;
      double ratio=deficit>0?Min(1,inOil/(area*deficit)):0;
      for(int j=0;j<sectors;j++){
        int idx=i+j;
        // 主模型均匀来油。可选充分再分布情景按缺油体积分配。
        double loc=ports296==0?1:1+sect296*Cos(ports296*(phi295+(j+.5)*2*PI/sectors-phase296)+k*PI);
        double add=mode295==1?dh295[idx]*ratio:Min(dep*loc,dh295[idx]);
        oil295[idx]+=add;dh295[idx]-=add;
        after+=oil295[idx];accept+=add;
        if(dh295[idx]<=1e-16)full++;
      }
      spare=inOil-accept*area;
      double drainV=leak*area,through=spare+(1-return295)*drainV;
      double change=(after-before)*area+return295*drainV-bank295[k];
      double err=(feed295*dt-through-change)/dt;
      bank295[k]=return295*drainV;
      int p=16*k;
      filmStats295[p]=after*area;filmStats295[p+1]=full/sectors;
      filmStats295[p+2]=drainV/dt;filmStats295[p+3]=spare/dt;
      filmStats295[p+4]=through/dt;filmStats295[p+5]=err;
      filmStats295[p+6]=accept*area/dt;filmStats295[p+7]=change/dt;
      filmStats295[p+8]=bank295[k]/dt;
      if(Abs(err)>1e-11)throw new Exception("局部质量守恒");
    }
 }

 void Limited295(int k,V3 er,double len,double vr,double swirl,double om,out double pr,out double pt,out double tv){
    if(len>=gg)throw new ArithmeticException("非正间隙，无数值截断");
    double f=.5,omf=(wi+om)*.5;
    if(k==0)advance295=dt*omf;
    (double sn,double cs)=SinCos(phi295+f*dt*omf);
    double a=er*ty295,b=er*tz295;
    double u=a*cs+b*sn,v=a*sn-b*cs;
    double wr=0,wt=0,vis=0,active295=0,loss=0,vmax=0,comp=0,psi=0,meanTheta=0;
    double da=2*PI/sectors;Krr=Krt=Ktt=gr=gtan=gload=0;
    for(int j=0;j<sectors;j++){
      int i=k*sectors+j;
      double co=u*cs295[j]-v*sn295[j],si=v*cs295[j]+u*sn295[j];
      double h=gg+len*co,inv=1/h;
      double closing=swirl*si-vr*co;
      // 线性步内封膜时刻。只有已经填满的收敛区产生相对正压，空区不承受拉力。
      double d=Max(0,closing-dh295[i]/dt);
      double theta=Min(1,oil295[i]*inv);
      double dp=d*inv*inv*inv;
      if(d>0){
        double t=inv*inv*inv;Krr+=co*co*t;Krt+=co*si*t;Ktt+=si*si*t;
      }
      if(h<6*sig296){
        double x=100*h/sig296;int id=Min(599,(int)x);
        double pn=gt[id]+(x-id)*(gt[id+1]-gt[id]),load=pn*da*rg*band;
        gr+=co*load;gtan+=si*load;gload+=load;diag[3]=Max(diag[3],pn);
      }
      sum[88+k]+=theta*inv*rg*band*da;diag[6]+=theta*inv*rg*band*da;diag[7]+=theta*rg*band*da;
      if(h<3*sig296)diag[12]+=da/(4*PI);
      if(d>0)diag[13]+=da/(4*PI)*(1-d/closing);
      wr+=co*dp;wt+=si*dp;vis+=theta*inv;
      {
        if(d>0)active295++;
        loss+=d;vmax=Max(vmax,dp);comp=Max(comp,(1-theta)*dp);psi+=Max(0,closing);meanTheta+=theta;

      }
    }
    etaGuide=FilmMu(filmT[k]);
    double fac=etaGuide*rg*band*band*band*da;
    Krr*=fac;Krt*=fac;Ktt*=fac;Kw=vis*etaGuide*rg*rg*rg*band*da;pr=wr*fac;pt=wt*fac;tv=vis*etaGuide*rg*rg*rg*band*da*(wi-om);
    {
      int p=16*k;
      filmStats295[p+9]=meanTheta/sectors;filmStats295[p+10]=active295/sectors;
      filmStats295[p+11]=rg*band*da*loss;filmStats295[p+12]=rg*band*da*psi;
      filmStats295[p+13]=1.5*etaGuide*band*band*vmax;
      filmStats295[p+14]=1.5*etaGuide*band*band*comp;
      filmStats295[p+15]=phi295;
    }
 }
 void Guide(V3 pos,V3 vel,V3 pole,V3 spin,ref V3 force,ref V3 mg){
  V3 axis=axes[0];double om=spin*axis;
  for(int side=-1;side<=1;side+=2){
   V3 lev=(side*arm)*pole,up=vel+(spin^lev),point=pos+lev,r=point-O[0],e=r-(r*axis)*axis;
   double len=e.len();V3 er=len>1e-15?(1/len)*e:new V3(0,1,0),et=axis^er;
   double vr=up*er,vt=up*et,swirl=.5*(wi+om)*len-vt;
   double pr=0,pt=0,tv=0;
   double h0=gg-len;stepMin=Min(h0,stepMin);

   Limited295(side<0?0:1,er,len,vr,swirl,om,out pr,out pt,out tv);



   double mp=-.5*len*pt;
   Deriv296(er,et,axis,lev,len);
   double mu296=fr296*Sign(wi-om),tr=-mu296*gtan,tt=mu296*gr,tm=mu296*gload*rg;
   double pe=(wi*len-vt)*gtan-vr*gr,pfr=(wi-om)*tm+(wi*len-vt)*tt-vr*tr;
   if(pfr< -1e-8)throw new Exception("boundary friction direction");
   diag[2]+=gload;diag[4]+=pfr;diag[5]+=pe;
   V3 F=(pr+gr+tr)*er+(pt+gtan+tt)*et,M=(tv+mp+tm)*axis;
   V3 M0=(r^F)+M;
   double shaft=wi*(M0*axis);
   double power=shaft-(up*F+spin*M);
   double visc=(wi-om)*tv,wedge=-(pr*vr+pt*vt+(wi+om)*mp);
   if(wedge< -1e-6||Abs(power-visc-wedge-pfr-pe)>1e-6)throw new Exception("guide power");

   force+=F;mg+=M+(lev^F);
   sum[71]+=tv*axis.x;sum[72]+=mp*axis.x;sum[73]+=len*.5;
   sum[74]+=pr;sum[75]+=pt;sum[76]+=F.len();sum[77]+=M0*axis;
   V3 tilt=M0-(M0*axis)*axis;
   sum[17]+=F.x;sum[18]+=F.y;sum[19]+=F.z;sum[20]+=tilt.y;sum[21]+=tilt.z;
   sum[90+(side<0?0:1)]+=visc+wedge;sum[92+(side<0?0:1)]+=pfr;sum[7]+=visc+wedge+pfr;sum[13]+=shaft;sum[22]+=M.x+(lev^F).x;
   sum[42]+=F.y;sum[43]+=F.z;sum[46]+=wedge;sum[47]+=visc;
   sum[48]+=gg-len<gg*limit?.5:0;sum[49]+=gload;sum[50]=Max(sum[50],len);
   sum[51]+=(pos^F).x;sum[52]+=mp;sum[53]+=pe;
  }
 }
 // 原阻力关联式的有符号延拓。Re→0 时的第一项写成线性系数，避免除零。
 double aero(double u){
  double av=Abs(u),re=p.rePerSpeed*av,x=re/5,y=re/263000;
  double rem=2.6*x/(1+Pow(x,1.52))+.411*Pow(y,.06)/(1+Pow(y,8))+.25*re/(1e6+re);
  return -p.dragArea*(24/p.rePerSpeed+av*rem)*u;
 }
 void Force(double[] a,double[] dy,bool store){
  Array.Clear(sum);

  double theta=a[Base],wc=a[Base+1],xc=a[Base+2],vc=a[Base+3];
  V3 Cc=new V3(xc,a[Base+4],a[Base+5]),Vc=new V3(vc,a[Base+6],a[Base+7]);
  V3 Fc=new V3(0,0,0);double mcage=0;

  V3 pole=CageAxis(a),ht=TransverseH(a,pole),spin=wc*pole+(1/jt)*ht;
  V3 dp=spin^pole,gy=new V3(-pole.y,1-pole.y*pole.y/(1+pole.x),-pole.y*pole.z/(1+pole.x)),gz=pole^gy;
  V3 moment=new V3();
  Fc+=prevF;moment+=prevM;
  // 自由外露表面受到的阻力矩。球拖曳和引导带由其他部分计算。
  double cageSlip=spin.x-p.coreOmega;
  double dragC=p.cageK*cageSlip*Abs(cageSlip);
  moment-=dragC*ex;
  sum[86]=dragC;sum[87]=dragC*spin.x;
  sum[16]-=dragC;sum[14]-=sum[87];
  mcage=moment.x;
  // guide status recorded only once by Correct296
  sum[24]=wc;sum[25]=xc;sum[44]=Cc.y;sum[45]=Cc.z;

  for(int i=0;i<Z;i++){
   int k=9*i;
   V3 P=new V3(a,k),V=new V3(a,k+3),W=new V3(a,k+6);
   V3 r=P-P.x*ex,et=(1/r.len())*r.tangent();
   double om=(et*V)/r.len();

   // 由流体控制体迭代的平均旋流，按固定空间轴计算。
   double fluid=p.coreOmega;
   V3 rel=W-fluid*ex;
   double wr=rel.len();
   V3 T=(-p.spinDrag*Sqrt(wr))*rel;
   double rad=r.len(),u=et*V;
   double uoil=fluid*rad,ft=aero(u-uoil);
   sum[67]+=W.len()/Z;sum[68]+=om*om*rad*mb/Z;
   double qdrag=-ft*(u-uoil),bg=fluid*T.x+ft*uoil;
   sum[14]+=bg;
   V3 F=ft*et;
   sum[8]+=qdrag;sum[9]-=T*rel;
   sum[15]+=(P^F).x;sum[16]+=T.x;sum[26]+=om/Z;

   if(Abs(F*V+T*W+qdrag-T*rel-bg)>2e-7)throw new Exception("oil power");

   Race(0,P,V,W,om,i,ref F,ref T,store);Race(1,P,V,W,om,i,ref F,ref T,store);
   // A cylindrical radial bore rotates with the cage. Both its transverse and axial offsets change the contact normal.
   (double sin,double cos)=SinCos(theta+2*PI*i/Z);
   V3 radial=cos*gy+sin*gz,tan=pole^radial;
   double sx=(P-Cc)*pole,sy=(P-Cc)*tan,dist=Sqrt(sx*sx+sy*sy),h=dist-gap;
   V3 no=(1/Max(1e-24,dist))*(sx*pole+sy*tan),l=R*no,point=P+l;
   V3 dv=V+(W^l)-(spin^(point-Cc))-Vc;
   double approach=dv*no;V3 slip=dv-approach*no;
   double speed=slip.len(),Q=0,Qt=0,Hf=0,film=0,tor=0;
   if(h>0){
    maxpenetration=Max(maxpenetration,h);
    double spring=kp*h*Sqrt(h);Q=Max(0,spring+cp*approach);
    double frac=1;
    if(starve>0 && Q>0){
     V3 centre=V-(spin^(P-Cc))-Vc,lever=(W-spin)^l;

     // 以架为参考系，最低间隙点在圆柱壁上的瞬时速度是 (R+gap)*dot(n) 加孔轴平移。
     V3 side=no^radial;
     double xfilm=.5*(slip*radial)-centre*radial;
     double yfilm=.5*(slip*side)-(R+gap)*(centre*side)/dist;
     double ue=Sqrt(xfilm*xfilm+yfilm*yfilm),E=2*p.reducedPocket;
     double asp=1.0339*Pow((R+gap)/gap,.636);
     film=starve*3.63*R*Pow(etaPocket*ue/(E*R),.68)*Pow(p.pressureVisc*E,.49)*Pow(Max(Q,1)/(E*R*R),-.073)*(1-Exp(-.68*asp));
     frac=Pow(1+Pow(film/rough,1.5),-4.0/3);
    }
    Qt=frac*Q;
    V3 friction=(-fmu*Qt/Sqrt(speed*speed+.0025))*slip;
    V3 force=friction-Q*no,tt=l^friction;
    F+=force;T+=tt;

    tor=((point-Cc)^force).x;mcage-=tor;moment-=(point-Cc)^force;Fc=Fc-force;
    Hf=-(friction*slip);

    sum[6]+=Hf;sum[23]+=tor;sum[27]+=Q/Z;sum[28]+=Q*approach;
    sum[29]+=(Q-spring)*approach;sum[40]+=tt.x;sum[41]+=Qt/Z;
    if(store){peak[i]=Max(peak[i],Q);}
   }


   V3 er=(1/rad)*r;
   sum[66]+=(F*er+mb*rad*om*om)/Z; // 径向惯性与合力
   sum[69]+=(T*et-jb*om*(W*er))/Z; // 随转坐标下陀螺项
   sum[70]+=jb*om*(W*er)/Z;
   F.Put(stageWrench,6*i);T.Put(stageWrench,6*i+3);
   V.Put(dy,k);((1/mb)*F).Put(dy,k+3);((1/jb)*T).Put(dy,k+6);
   if(store){
    snap[i*H]=om;snap[i*H+11]=Q;snap[i*H+12]=h;snap[i*H+13]=Hf;

   }
  }

   (Fc-prevF).Put(stageWrench,6*Z);(moment-prevM).Put(stageWrench,6*Z+3);
  double ma=moment*pole;
  if(Abs(moment.x-mcage)>1e-9)throw new Exception("X moment");
  // 无扭旋基底的几何相位修正。空间角动量导数严格等于合外矩。
  dy[Base]=wc+(pole.y*dp.z-pole.z*dp.y)/(1+pole.x);
  dy[Base+1]=ma/jc;
  V3 dh=moment-ma*pole-(jc*wc)*dp;
  dy[Base+8]=dp.y;dy[Base+9]=dp.z;dy[Base+10]=dh.y;dy[Base+11]=dh.z;
  dy[Base+2]=vc;dy[Base+3]=Fc.x/mc;
  dy[Base+4]=Vc.y;dy[Base+5]=Vc.z;dy[Base+6]=Fc.y/mc;dy[Base+7]=Fc.z/mc;
 }
 void conserved(double[] a,double[] dst){
  double kin=.5*jc*a[Base+1]*a[Base+1]+.5*mc*a[Base+3]*a[Base+3],am=jc*a[Base+1];
  V3 pole=CageAxis(a),ht=TransverseH(a,pole);am=am*pole.x+ht.x;kin+=.5*(ht*ht)/jt;
  kin+=.5*mc*(Pow(a[Base+6],2)+Pow(a[Base+7],2));
  am+=mc*(a[Base+4]*a[Base+7]-a[Base+5]*a[Base+6]);
  for(int i=0;i<Z;i++){
   int k=9*i;V3 p=new V3(a,k),v=new V3(a,k+3),w=new V3(a,k+6);
   kin+=.5*(mb*(v*v)+jb*(w*w));am+=mb*(p^v).x+jb*w.x;
  }
  dst[0]=kin;dst[1]=am;
 }
 void Write(BinaryWriter w,double[] a){w.Write(MemoryMarshal.AsBytes(a.AsSpan()));}
 void Run(string path){
   double[] tmp=new double[N],dx=new double[N],delta=new double[N],cc=new double[2];
   int minI=Z,minO=Z;double minGap=gg,maxGT=0,errMass=0,maxNewton=0;
   using var w=new BinaryWriter(new BufferedStream(File.Create(path),1024*1024));
   using var audit=new BinaryWriter(new BufferedStream(File.Create(path+".rk"),1024*1024));
   conserved(state,cc);Write(w,state);Write(w,cc);
   for(int j=0;j<p.steps;j++){
     stepMin=gg;Array.Copy(state,pre,N);
     for(int stage=0;stage<4;stage++){

       rkIndex=4*j+stage;
       Force(stage==0?state:tmp,dx,stage==0);
       if(stage==0){
         int ni=0,no=0;
         for(int i=0;i<Z;i++){
           if(contacts[i*4+1]>0)ni++;if(contacts[i*4+3]>0)no++;
         }
         minI=Min(minI,ni);minO=Min(minO,no);
       }
       double coeff=(stage==0||stage==3)?1:2;
       double weight=coeff/(6*skip);
       for(int k=0;k<L;k++)block[k]+=weight*sum[k];
       for(int k=0;k<impulse.Length;k++)impulse[k]+=weight*stageWrench[k];
       if(stage==3){for(int k=0;k<N;k++)state[k]+=dt/6*(delta[k]+dx[k]);}
       else{
         double h=stage==2?dt:.5*dt;
         for(int k=0;k<N;k++){tmp[k]=state[k]+h*dx[k];delta[k]=stage==0?dx[k]:delta[k]+2*dx[k];}
       }
     }
     Correct296();
     for(int k=0;k<6;k++)impulse[6*Z+k]+=impulseCorrection[k]/skip;
     Project295(false);
     for(int k=0;k<2;k++)UpdateHeat(k);
     errMass=Max(errMass,Max(Abs(filmStats295[5]),Abs(filmStats295[21])));
     minGap=Min(minGap,stepMin);maxGT=Max(maxGT,diag[2]);maxNewton=Max(maxNewton,diag[1]);
     if((j+1)%skip==0){
       conserved(state,cc);
       if(!double.IsFinite(cc[0])||cc[0]>1e6)throw new Exception("nonfinite energy");
       Write(w,state);Write(w,cc);Write(w,block);Write(w,impulse);Write(w,peak);
       Write(w,new[]{minGap,maxGT,errMass,maxNewton,(double)minI,(double)minO});
       Write(audit,guard);Array.Clear(guard);
       Array.Clear(block);Array.Clear(impulse);Array.Clear(peak);
       minGap=gg;minI=minO=Z;maxGT=errMass=maxNewton=0;
     }
   }
   using var tail=new BinaryWriter(File.Create(path+".balls"));
   rkIndex=-1;
   Force(state,dx,true);Write(tail,snap);Write(tail,details);
 }
 // 18.2 旁路观测。每步四级，按球序定位正载查表调用，不改变插值、截断或动力学。
 int rkIndex=-1;
 readonly double[] guard=new double[62];
 [MethodImpl(MethodImplOptions.NoInlining)]
 void Observe(int j,int ball,double Q,double U,double vx,double vy,double wx,double wy,double spin,double cs){
   int o=j*31;
   double code=20.0*rkIndex+ball;
   bool first=guard[o]==0;
   guard[o]++;
   var center=p.atlas[j][0];
   var scales=p.scales[j];
   var patch=p.patch[j];
   Span<double> values=stackalloc double[8]{Q,U,vx,vy,wx,wy,spin,cs};
   double box=0, u=0, v=0;
   for(int k=0;k<8;k++){
     double z=(values[k]-center[k])/scales[k];
     if(first || z<guard[o+7+k]) guard[o+7+k]=z;
     if(first || z>guard[o+15+k]) guard[o+15+k]=z;
     if(Abs(z)>1) guard[o+23+k]++;
     box=Max(box,Abs(z));
     if(patch.Length>0){u+=patch[0][k]*z; v+=patch[1][k]*z;}
   }
   double span=Max(Abs(u),Abs(v));
   if(!double.IsFinite(box+span))throw new ArithmeticException("子步查表输入无效");
   if(box>1) guard[o+1]++;
   if(span>1) guard[o+2]++;
   if(first || box>guard[o+3]){guard[o+3]=box; guard[o+4]=code;}
   if(first || span>guard[o+5]){guard[o+5]=span; guard[o+6]=code;}
 }
 public static void Simulate(string input,string output){
   var opts=new JsonSerializerOptions{IncludeFields=true};
   var args=JsonSerializer.Deserialize<Parameters>(File.ReadAllText(input),opts);
   new Solver(args).Run(output);
 }
}
}

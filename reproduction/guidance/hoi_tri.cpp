#include <cmath>
#include <algorithm>
extern "C" void draw(unsigned char* rgb,float* z,int w,int h,const float* v,const int* f,int n,int r,int g,int b){
 for(int i=0;i<n;i++){
  auto a=v+3*f[3*i], c=v+3*f[3*i+1], d=v+3*f[3*i+2];
  float x1=c[0]-a[0],y1=c[1]-a[1],z1=c[2]-a[2],x2=d[0]-a[0],y2=d[1]-a[1],z2=d[2]-a[2],det=x1*y2-x2*y1;
  if(std::abs(det)<0.0001f)continue;
  float nx=y1*z2-y2*z1,ny=z1*x2-z2*x1,nz=det;
  float light=(nx*(-.38f)+ny*(-.56f)+nz*.73f)/std::sqrt(nx*nx+ny*ny+nz*nz);
  float s=.57f+.43f*std::abs(light);
  for(int y=std::max(0,(int)std::floor(std::min({a[1],c[1],d[1]})));y<=std::min(h-1,(int)std::ceil(std::max({a[1],c[1],d[1]})));y++)
   for(int x=std::max(0,(int)std::floor(std::min({a[0],c[0],d[0]})));x<=std::min(w-1,(int)std::ceil(std::max({a[0],c[0],d[0]})));x++){
    float dx=x+.5f-a[0],dy=y+.5f-a[1],u=(dx*y2-dy*x2)/det,t=(dy*x1-dx*y1)/det;
    if(u<0||t<0||u+t>1)continue;
    float depth=a[2]+u*z1+t*z2;int k=y*w+x;
    if(depth<=z[k])continue;
    z[k]=depth;rgb[k*3]=r*s;rgb[k*3+1]=g*s;rgb[k*3+2]=b*s;
   }
 }
}

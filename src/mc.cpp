#include <algorithm>
#include <vector>
#include <cmath>
using namespace std;
static vector<vector<pair<double,int>>> hi;
static const double *bank;
static int M;
extern "C" void setup(const double *v,int n,int m){
 bank=v; M=m;hi.clear();hi.resize(n);
 for(int t=0;t<n;t++)for(int j=0;j<M;j++)if(bank[t*M+j]>2.7)hi[t].push_back({bank[t*M+j],j});
 for(auto &row:hi)sort(row.rbegin(),row.rend());
}
extern "C" int count(const double *b,int n){
 vector<unsigned char> flags(M,0);
 for(int t=0;t<n;t++){
   if(b[t]<2.7){for(int j=0;j<M;j++)if(bank[t*M+j]>b[t])flags[j]=1;}
   else for(auto el:hi[t]){if(el.first<=b[t])break;flags[el.second]=1;}
 }
 int k=0;for(auto z:flags)k+=z;return k;
}

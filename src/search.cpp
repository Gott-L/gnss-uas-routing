// CSR A* with consistent octile heuristic on a square grid. All price terms nonnegative.
#include <vector>
#include <queue>
#include <cmath>
#include <algorithm>
#include <tuple>
using namespace std;
extern "C" int shortest(int n,int cols,double pitch,const int* row,const int* col,const double* len,
 const double* resource,int start,int goal,double price,int* path){
 using Item=tuple<double,double,int>;
 priority_queue<Item,vector<Item>,greater<Item>> heap;
 vector<double> d(n,INFINITY); vector<int> pred(n,-1);
 d[start]=0;heap.emplace(0,0,start);
 while(!heap.empty()){
  auto [f,g,i]=heap.top();heap.pop();
  if(g>d[i])continue;
  if(i==goal){
    int m=0;
    while(i!=-1){path[m++]=i;i=pred[i];}
    reverse(path,path+m);return m;
  }
  for(int k=row[i];k<row[i+1];k++){
   int j=col[k];double y=g+len[k]+price*resource[k];
   if(y<d[j]){
    d[j]=y;pred[j]=i;
    int x=abs(j%cols-goal%cols),z=abs(j/cols-goal/cols);
    double h=pitch*(max(x,z)+(sqrt(2.)-1)*min(x,z));
    heap.emplace(y+h,y,j);
   }
  }
 }
 return 0;
}


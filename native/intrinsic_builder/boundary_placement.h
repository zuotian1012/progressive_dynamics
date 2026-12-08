// Preserve polygonal material boundaries while allowing straight-edge removal.
#pragma once
#include <Eigen/Core>
#include <map>
#include <memory>
#include <vector>
#include <algorithm>

struct MaterialBoundary { bool boundary=false, corner=false; };

inline auto material_boundary(const Eigen::MatrixXd& V,const Eigen::MatrixXi& F) {
    auto result=std::make_shared<std::vector<MaterialBoundary>>(V.rows()+1);
    std::map<std::pair<int,int>,int> counts;
    for(int i=0;i<F.rows();++i)for(int j=0;j<3;++j)
        ++counts[std::minmax(F(i,j),F(i,(j+1)%3))];
    std::vector<std::vector<int>> neighbors(V.rows());
    for(const auto& [e,count]:counts)if(count==1) {
        neighbors[e.first].push_back(e.second);neighbors[e.second].push_back(e.first);
    }
    for(int i=0;i<V.rows();++i)if(!neighbors[i].empty()) {
        auto& f=(*result)[i];f.boundary=true;f.corner=true;
        if(neighbors[i].size()==2) {
            Eigen::Vector3d a=V.row(neighbors[i][0])-V.row(i),b=V.row(neighbors[i][1])-V.row(i);
            if(a.norm()>0 && b.norm()>0)
                f.corner=(a.normalized()+b.normalized()).norm()>1e-8;
        }
    }
    return result;
}

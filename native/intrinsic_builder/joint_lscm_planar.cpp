// Keep upstream LSCM intact for curved patches; use physical coordinates for planes.
#define joint_lscm upstream_joint_lscm
#include "../../third_party/surface_multigrid/src/joint_lscm.cpp"
#undef joint_lscm

namespace {
bool covers(const Eigen::MatrixXd& query,const Eigen::MatrixXd& uv,const Eigen::MatrixXi& faces) {
    for(int i=0;i<query.rows();++i) {
        bool found=false;
        for(int j=0;j<faces.rows();++j) {
            Eigen::Vector2d a=uv.row(faces(j,0)),b=uv.row(faces(j,1)),c=uv.row(faces(j,2));
            Eigen::Matrix2d D;D.col(0)=b-a;D.col(1)=c-a;
            if(D.determinant()<=1e-14)return false;
            Eigen::Vector2d w=D.inverse()*(query.row(i).transpose()-a);
            if(w.minCoeff()>=-1e-10 && w.sum()<=1+1e-10){found=true;break;}
        }
        if(!found)return false;
    }
    return true;
}
}

bool joint_lscm(const Eigen::MatrixXd& pre,const Eigen::MatrixXi& fp,
               const Eigen::MatrixXd& post,const Eigen::MatrixXi& fq,
               const int& vi,const int& vj,const std::vector<int>& ns,const std::vector<int>& nd,
               Eigen::MatrixXd& up,Eigen::MatrixXd& uq) {
    Eigen::Vector3d origin=pre.row(fp(0,0)),e=pre.row(fp(0,1)).transpose()-origin;
    Eigen::Vector3d second=pre.row(fp(0,2)).transpose()-origin;
    Eigen::Vector3d n=e.cross(second);
    double scale=(pre.rowwise()-origin.transpose()).rowwise().norm().maxCoeff();
    if(scale<=0 || n.norm()==0)return false;
    e.normalize();n.normalize();Eigen::Vector3d v=n.cross(e);
    double distance=((pre.rowwise()-origin.transpose())*n).cwiseAbs().maxCoeff();
    if(distance>1e-12*scale)
        return upstream_joint_lscm(pre,fp,post,fq,vi,vj,ns,nd,up,uq);
    if(((post.rowwise()-origin.transpose())*n).cwiseAbs().maxCoeff()>1e-12*scale)return false;
    // Preserve upstream's stricter physical triangle-quality gate at boundaries.
    if(std::find(ns.begin(),ns.end(),-1)!=ns.end() || std::find(nd.begin(),nd.end(),-1)!=nd.end()) {
        for(int j=0;j<fq.rows();++j) {
            Eigen::Vector3d a=post.row(fq(j,1))-post.row(fq(j,0));
            Eigen::Vector3d b=post.row(fq(j,2))-post.row(fq(j,0));
            double quality=2*std::sqrt(3.)*a.cross(b).norm()/(a.squaredNorm()+b.squaredNorm()+(a-b).squaredNorm());
            if(!std::isfinite(quality) || quality<.3)return false;
        }
    }
    Eigen::Matrix<double,3,2> basis;basis.col(0)=e;basis.col(1)=v;
    up=(pre.rowwise()-origin.transpose())*basis/scale;
    uq=(post.rowwise()-origin.transpose())*basis/scale;
    // The removed vertex is not part of the post mesh. Test referenced vertices only.
    Eigen::MatrixXd post_queries(3*fq.rows(),2);
    for(int j=0;j<fq.rows();++j)for(int k=0;k<3;++k)post_queries.row(3*j+k)=uq.row(fq(j,k));
    if(!covers(up,uq,fq) || !covers(post_queries,up,fp))return false;
    return check_valid_UV_lscm(pre,up,fp,post,uq,fq,vi,vj,ns,nd);
}

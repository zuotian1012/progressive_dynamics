// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from Liu et al., surface_multigrid_code adc49abe10a97200a3a5735bd370e98560091a37.
// Local probabilistic metric and material-boundary placement constraints.
#include "SSP_qslim.h"
#include "probabilistic_metric.h"
#include "boundary_placement.h"

bool SSP_qslim(
    const Eigen::MatrixXd & V,
    const Eigen::MatrixXi & F,
    const size_t max_m,
    Eigen::MatrixXd & U,
    Eigen::MatrixXi & G,
    Eigen::VectorXi & J,
    Eigen::VectorXi & I,
    std::vector<single_collapse_data> & decInfo,
    std::vector<std::vector<int>> & decIM,
    Eigen::VectorXi & FIM)
{
  using namespace igl;
  using namespace std;
  decInfo.reserve(F.rows() - max_m); // reserve a big enough size for decInfo
  decIM.reserve(F.rows()); // reserve a big enough size for decIM
  for (int ii=0; ii<F.rows(); ii++)
    decIM.push_back(vector<int>());

  // Original number of faces
  const int orig_m = F.rows();
  // Tracking number of faces
  int m = F.rows();
  typedef Eigen::MatrixXd DerivedV;
  typedef Eigen::MatrixXi DerivedF;
  DerivedV VO;
  DerivedF FO;
  igl::connect_boundary_to_infinity(V,F,VO,FO);
  // decimate will not work correctly on non-edge-manifold meshes. By extension
  // this includes meshes with non-manifold vertices on the boundary since these
  // will create a non-manifold edge when connected to infinity.

  if(!is_edge_manifold(FO))
  {
    return false;
  }
  Eigen::VectorXi EMAP;
  Eigen::MatrixXi E,EF,EI;
  edge_flaps(FO,E,EMAP,EF,EI);
  // Quadrics per vertex
  typedef std::tuple<Eigen::MatrixXd,Eigen::RowVectorXd,double> Quadric;
  std::vector<Quadric> quadrics;
  // compute_vertex_quadrics(VO,FO,EMAP,EF,EI,quadrics);
  per_vertex_point_to_plane_quadrics(VO,FO,EMAP,EF,EI,quadrics);
  pd_metric::add_uncertainty(VO,FO,quadrics);
  // State variables keeping track of edge we just collapsed
  int v1 = -1;
  int v2 = -1;
  // Callbacks for computing and updating metric
  decimate_cost_and_placement_func cost_and_placement;
  decimate_pre_collapse_func       pre_collapse;
  decimate_post_collapse_func      post_collapse;
  SSP_qslim_optimal_collapse_edge_callbacks(
    E,quadrics,v1,v2, cost_and_placement, pre_collapse,post_collapse);
  auto boundary=material_boundary(V,F);
  const auto unconstrained=cost_and_placement;
  cost_and_placement=[boundary,unconstrained,&quadrics](const int e,const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,const Eigen::MatrixXi& edges,const Eigen::VectorXi& EMAP,
    const Eigen::MatrixXi& EF,const Eigen::MatrixXi& EI,double& cost,Eigen::RowVectorXd& p) {
    int a=edges(e,0),b=edges(e,1),infinity=V.rows()-1;
    p=Eigen::RowVector3d::Zero();cost=std::numeric_limits<double>::infinity();
    if(a==infinity || b==infinity)return;
    const auto fa=(*boundary)[a],fb=(*boundary)[b];
    if(!fa.boundary && !fb.boundary){unconstrained(e,V,F,edges,EMAP,EF,EI,cost,p);return;}
    auto q=quadrics[a]+quadrics[b];
    const auto& A=std::get<0>(q);const auto& linear=std::get<1>(q);
    if(fa.boundary && fb.boundary) {
      bool on_edge=false;
      for(int side=0;side<2;++side)if(EF(e,side)>=0)
        for(int j=0;j<3;++j)on_edge|=F(EF(e,side),j)==infinity;
      if(!on_edge || (fa.corner && fb.corner))return;
      if(fa.corner || fb.corner)p=V.row(fa.corner?a:b);
      else {
        Eigen::RowVector3d d=V.row(b)-V.row(a);
        double denom=d.dot(d*A);
        double t=denom>0 ? -d.dot(V.row(a)*A+linear)/denom : .5;
        p=V.row(a)+std::clamp(t,0.,1.)*d;
      }
    } else p=V.row(fa.boundary?a:b);
    cost=p.dot(p*A)+2*p.dot(linear)+std::get<2>(q);
    if(!std::isfinite(cost))cost=std::numeric_limits<double>::infinity();
  };
  const auto update_quadrics=post_collapse;
  post_collapse=[boundary,update_quadrics,&v1,&v2](const auto& V,const auto& F,const auto& E,
    const auto& EMAP,const auto& EF,const auto& EI,const auto& Q,const auto& EQ,const auto& C,
    int e,int e1,int e2,int f1,int f2,bool collapsed) {
    update_quadrics(V,F,E,EMAP,EF,EI,Q,EQ,C,e,e1,e2,f1,f2,collapsed);
    if(collapsed) {
      MaterialBoundary next;
      next.boundary=(*boundary)[v1].boundary || (*boundary)[v2].boundary;
      next.corner=(*boundary)[v1].corner || (*boundary)[v2].corner;
      (*boundary)[std::min(v1,v2)]=next;
    }
  };
  // Optional fixed material boundary for controlled displacement experiments.
  // Never collapse an edge incident on a boundary node, so positions and IDs
  // of all original boundary vertices survive every hierarchy level.
  if(pd_metric::lock_boundary) {
    std::vector<bool> locked(VO.rows(),false);
    for(int f=orig_m;f<FO.rows();++f)
      for(int j=0;j<3;++j) locked[FO(f,j)]=true;
    const auto original_cost=cost_and_placement;
    cost_and_placement=[locked,original_cost](const int e,const Eigen::MatrixXd& V,
      const Eigen::MatrixXi& F,const Eigen::MatrixXi& edges,const Eigen::VectorXi& EMAP,
      const Eigen::MatrixXi& EF,const Eigen::MatrixXi& EI,double& cost,Eigen::RowVectorXd& p) {
      if(locked[edges(e,0)] || locked[edges(e,1)]) {
        cost=std::numeric_limits<double>::infinity();p=V.row(edges(e,0));return;
      }
      original_cost(e,V,F,edges,EMAP,EF,EI,cost,p);
    };
  }
  // Call to greedy decimator
  bool ret = SSP_midpoint(
    VO, FO,
    cost_and_placement,
    max_faces_stopping_condition(m,orig_m,max_m),
    pre_collapse,
    post_collapse,
    E, EMAP, EF, EI,
    U, G, J, I, decInfo, decIM,FIM);
  // Remove phony boundary faces and clean up
  const Eigen::Array<bool,Eigen::Dynamic,1> keep = (J.array()<orig_m);
  igl::slice_mask(Eigen::MatrixXi(G),keep,1,G);
  igl::slice_mask(Eigen::VectorXi(J),keep,1,J);
  Eigen::VectorXi _1,I2;
  igl::remove_unreferenced(Eigen::MatrixXd(U),Eigen::MatrixXi(G),U,G,_1,I2);
  igl::slice(Eigen::VectorXi(I),I2,1,I);

  return ret;
}

#pragma once
// CPU reference bridge: native C-IPC Newton/contact, native fine-shell elasticity.
// Hooks are scoped to one X storage, never enabled implicitly for another scene.
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <Utils/STDCONTAINER.h>
#include <unordered_map>
#include <cmath>
#include <stdexcept>

namespace JGSL {
namespace pdpy = pybind11;
using PDArray = pdpy::array_t<double, pdpy::array::c_style | pdpy::array::forcecast>;
struct PDHook;
inline std::unordered_map<const void*, PDHook*>& PD_Registry() {
    static std::unordered_map<const void*, PDHook*> registry;
    return registry;
}
template<class T, int dim>
PDArray PD_Positions(MESH_NODE<T, dim>& X, int n) {
    PDArray result({n, dim}); auto out = result.template mutable_unchecked<2>();
    for(int i=0;i<n;++i) for(int d=0;d<dim;++d)
        out(i,d) = std::get<0>(X.Get_Unchecked(i))[d];
    return result;
}
inline void PD_Check(const PDArray& a, int n, int dim) {
    if(a.ndim()!=2 || a.shape(0)!=n || a.shape(1)!=dim)
        throw std::runtime_error("PD array shape mismatch");
    for(ssize_t i=0;i<a.size();++i) if(!std::isfinite(a.data()[i]))
        throw std::runtime_error("Nonfinite PD state or derivative");
}
struct PDHook {
    const void* key;
    int n, max_iterations;
    pdpy::object evaluator;
    pdpy::object diagnostic = pdpy::none(); // optional, read-only observation
    PDArray prediction;
    bool prediction_ready = false;
    double preview_gamma=0, preview_alpha=0, preview_feasible_alpha=0, preview_rms=0;
    double preview_energy_before=0, preview_energy_trial=0;
    bool preview_stopped=false, search_is_gd=false;
    PDHook(MESH_NODE<double,3>& X, int count, pdpy::object fn, int budget)
        : key(&X), n(count), max_iterations(budget), evaluator(fn) {
        if(n<3 || n>X.size || budget<3 || PD_Registry().count(key))
            throw std::runtime_error("Invalid or duplicate PD hook");
        PD_Registry()[key]=this;
    }
    ~PDHook() { PD_Registry().erase(key); }
    void set_prediction(PDArray a) {
        PD_Check(a,n,3); prediction=PDArray({n,3});
        std::copy(a.data(),a.data()+a.size(),prediction.mutable_data()); prediction_ready=true;
        preview_stopped=false;
    }
    void clear_prediction() { prediction_ready=false; }
    void set_diagnostic(pdpy::object fn) { diagnostic=fn; }
    void configure_preview(int level,int finest,double gamma) {
        if(!std::isfinite(gamma) || gamma<0 || gamma>=1 || level<0 || finest<level || (gamma>0 && level==finest))
            throw std::runtime_error("Preview stop requires a coarse level and 0 <= gamma < 1");
        preview_gamma=gamma;
    }
    pdpy::dict preview_info() const {
        pdpy::dict d;d["stopped"]=preview_stopped;d["gamma"]=preview_gamma;
        if(preview_stopped) {
            d["reason"]="coarse_line_search_stagnation";
            d["alpha"]=preview_alpha;d["feasible_alpha"]=preview_feasible_alpha;
            d["direction_rms"]=preview_rms;d["energy_before"]=preview_energy_before;
            d["trial_energy"]=preview_energy_trial;d["restored_pre_search_position"]=true;
        }
        return d;
    }
};
template<class T,int dim>
PDHook* PD_Find(MESH_NODE<T,dim>& X) {
    auto it=PD_Registry().find(&X);
    return it==PD_Registry().end() ? nullptr : it->second;
}
template<class T,int dim>
bool PD_Has(MESH_NODE<T,dim>& X) { return PD_Find(X)!=nullptr; }

template<class T,int dim,class Matrix>
void PD_Diagnostic_Direction(MESH_NODE<T,dim>& X,const std::vector<T>& sol,
    const std::vector<T>& rhs,Matrix& matrix,int iteration,bool useGD) {
    auto p=PD_Find(X); if(!p) return;
    p->search_is_gd=useGD;
    if(p->diagnostic.is_none()) return;
    PDArray direction({int(X.size),dim}), gradient({int(X.size),dim});
    for(size_t i=0;i<sol.size();++i) {
        direction.mutable_data()[i]=sol[i]; gradient.mutable_data()[i]=-rhs[i];
    }
    double relative=-1;
    if(!useGD) {
        Eigen::Map<const Eigen::VectorXd> d(sol.data(),sol.size()), b(rhs.data(),rhs.size());
        relative=(matrix.Get_Matrix()*d-b).norm()/std::max(b.norm(),1e-300);
    }
    p->diagnostic("direction",PD_Positions(X,X.size),direction,gradient,iteration,useGD,relative);
}
template<class T,int dim>
void PD_Diagnostic_Energy(MESH_NODE<T,dim>& X,T energy,bool valid,T alpha) {
    auto p=PD_Find(X); if(p && !p->diagnostic.is_none())
        p->diagnostic("energy",energy,valid,alpha);
}
template<class T,int dim>
bool PD_Try_Preview_Stop(MESH_NODE<T,dim>& X,T alpha,T feasibleAlpha,
    const std::vector<T>& direction,T timeScale,T tolerance,int freeNodes,T dbcStiff,T before,T trial) {
    auto p=PD_Find(X);
    if(!p || p->preview_gamma<=0 || p->search_is_gd || dbcStiff!=0 || freeNodes<=0
        || !(alpha<p->preview_gamma && feasibleAlpha>p->preview_gamma)
        || !std::isfinite(before) || !std::isfinite(trial)) return false;
    T norm2=0;for(T v:direction) norm2+=v*v;
    T rms=std::sqrt(norm2/freeNodes)/timeScale;
    if(!std::isfinite(rms) || rms<=tolerance) return false; // retain native convergence branch
    p->preview_stopped=true;p->preview_alpha=alpha;p->preview_feasible_alpha=feasibleAlpha;
    p->preview_rms=rms;p->preview_energy_before=before;p->preview_energy_trial=trial;
    return true;
}
template<class T,int dim>
bool PD_Preview_Stopped(MESH_NODE<T,dim>& X) {
    auto p=PD_Find(X);return p && p->preview_stopped;
}
template<class T,int dim>
T PD_Energy(MESH_NODE<T,dim>& X,T h) {
    auto p=PD_Find(X);
    double e=p->evaluator(PD_Positions(X,p->n),h,0,true).template cast<double>();
    // Infinity is a valid infeasible line-search trial; NaN is a bridge failure.
    if(std::isnan(e)) throw std::runtime_error("NaN PD proxy energy");
    return T(e);
}
template<class T,int dim>
void PD_Gradient(MESH_NODE<T,dim>& X,T h,MESH_NODE_ATTR<T,dim>& attr) {
    auto p=PD_Find(X);
    auto g=p->evaluator(PD_Positions(X,p->n),h,1,true).template cast<PDArray>();
    PD_Check(g,p->n,dim); auto a=g.template unchecked<2>();
    for(int i=0;i<p->n;++i) for(int d=0;d<dim;++d)
        std::get<FIELDS<MESH_NODE_ATTR<T,dim>>::g>(attr.Get_Unchecked(i))[d]+=a(i,d);
}
template<class T,int dim>
void PD_Hessian(MESH_NODE<T,dim>& X,T h,bool spd,std::vector<Eigen::Triplet<T>>& trips) {
    auto p=PD_Find(X);
    pdpy::tuple result=p->evaluator(PD_Positions(X,p->n),h,2,spd).template cast<pdpy::tuple>();
    auto rows=result[0].cast<pdpy::array_t<int,pdpy::array::c_style|pdpy::array::forcecast>>();
    auto cols=result[1].cast<pdpy::array_t<int,pdpy::array::c_style|pdpy::array::forcecast>>();
    auto vals=result[2].cast<PDArray>();
    if(rows.size()!=cols.size() || rows.size()!=vals.size()) throw std::runtime_error("Bad PD Hessian");
    for(size_t i=0;i<rows.size();++i) {
        if(rows.data()[i]<0 || cols.data()[i]<0 || rows.data()[i]>=p->n*dim || cols.data()[i]>=p->n*dim || !std::isfinite(vals.data()[i]))
            throw std::runtime_error("Invalid PD Hessian entry");
        trips.emplace_back(rows.data()[i],cols.data()[i],vals.data()[i]);
    }
}
template<class T,int dim>
void PD_Predict(MESH_NODE<T,dim>& X,MESH_NODE<T,dim>& Xtilde,T h,const std::vector<T>& acceleration) {
    auto p=PD_Find(X); if(!p) return;
    if(!p->prediction_ready) throw std::runtime_error("PD prediction missing for step");
    auto a=p->prediction.template unchecked<2>();
    for(int i=0;i<p->n;++i) for(int d=0;d<dim;++d)
        std::get<0>(Xtilde.Get_Unchecked(i))[d]=a(i,d)+h*h*acceleration[i*dim+d];
    p->prediction_ready=false;
}
template<class T,int dim>
void PD_Check_Budget(MESH_NODE<T,dim>& X,int iteration) {
    auto p=PD_Find(X);
    if(p && iteration>=p->max_iterations) throw std::runtime_error("PD native Newton budget exhausted (not accepted)");
}
// Native evaluation of ONLY the proxy shell's membrane and bending terms.
// Contact, strain, inertia and friction remain in the current-level native solve.
inline pdpy::object PD_Evaluate_Shell(pdpy::object sim,PDArray positions,double h,int order,bool spd) {
    auto& X=sim.attr("X").cast<MESH_NODE<double,3>&>();
    PD_Check(positions,X.size,3); auto x=positions.unchecked<2>();
    for(int i=0;i<X.size;++i) for(int d=0;d<3;++d) std::get<0>(X.Get_Unchecked(i))[d]=x(i,d);
    auto& elems=sim.attr("Elem").cast<MESH_ELEM<2>&>();
    auto& attr=sim.attr("nodeAttr").cast<MESH_NODE_ATTR<double,3>&>();
    auto& ea=sim.attr("elemAttr").cast<MESH_ELEM_ATTR<double,2>&>();
    auto& elastic=sim.attr("elasticity").cast<FIXED_COROTATED<double,2>&>();
    auto& edges=sim.attr("edge2tri").cast<std::map<std::pair<int,int>,int>&>();
    auto& stencil=sim.attr("edgeStencil").cast<std::vector<VECTOR<int,4>>&>();
    auto& info=sim.attr("edgeInfo").cast<std::vector<VECTOR<double,3>>&>();
    double thickness=sim.attr("thickness").cast<double>(), bend=sim.attr("bendingStiffMult").cast<double>();
    std::vector<bool> dbc(X.size,false);
    if(order==0) {
        double e=0;
        Compute_Membrane_Energy(elems,h,dbc,X,attr,ea,elastic,e);
        Compute_Bending_Energy<double,3,false>(elems,h,edges,stencil,info,thickness,bend,dbc,X,attr,ea,elastic,e);
        return pdpy::float_(e);
    }
    if(order==1) {
        attr.Fill<FIELDS<MESH_NODE_ATTR<double,3>>::g>(VECTOR<double,3>(0));
        Compute_Membrane_Gradient(elems,h,dbc,X,attr,ea,elastic);
        Compute_Bending_Gradient<double,3,false>(elems,h,edges,stencil,info,thickness,bend,dbc,X,attr,ea,elastic);
        PDArray result({int(X.size),3}); auto g=result.mutable_unchecked<2>();
        for(int i=0;i<X.size;++i) for(int d=0;d<3;++d)
            g(i,d)=std::get<FIELDS<MESH_NODE_ATTR<double,3>>::g>(attr.Get_Unchecked(i))[d];
        return result;
    }
    if(order!=2) throw std::runtime_error("Unknown PD derivative order");
    std::vector<Eigen::Triplet<double>> trips;
    Compute_Membrane_Hessian(elems,h,spd,dbc,X,attr,ea,elastic,trips);
    Compute_Bending_Hessian<double,3,false>(elems,h,spd,edges,stencil,info,thickness,bend,dbc,X,attr,ea,elastic,trips);
    pdpy::array_t<int> rows(trips.size()),cols(trips.size()); PDArray vals(trips.size());
    for(size_t i=0;i<trips.size();++i) { rows.mutable_data()[i]=trips[i].row();cols.mutable_data()[i]=trips[i].col();vals.mutable_data()[i]=trips[i].value(); }
    return pdpy::make_tuple(rows,cols,vals);
}
inline void Export_PD(pdpy::module& m) {
    m.attr("PD_BRIDGE_VERSION")=2;
    m.attr("PD_ELASTIC_HESSIAN")="current_level_native_projected";
    pdpy::class_<PDHook>(m,"PDHook")
        .def(pdpy::init<MESH_NODE<double,3>&,int,pdpy::object,int>(),pdpy::keep_alive<1,2>())
        .def("set_prediction",&PDHook::set_prediction)
        .def("set_diagnostic",&PDHook::set_diagnostic)
        .def("configure_preview",&PDHook::configure_preview)
        .def("preview_info",&PDHook::preview_info)
        .def("clear_prediction",&PDHook::clear_prediction);
    m.def("pd_positions",[](MESH_NODE<double,3>& X) {return PD_Positions(X,X.size);});
    m.def("pd_shell",&PD_Evaluate_Shell);
    m.def("pd_velocity",[](MESH_NODE_ATTR<double,3>& attr) {
        PDArray result({int(attr.size),3});auto a=result.mutable_unchecked<2>();
        for(int i=0;i<attr.size;++i) for(int d=0;d<3;++d)
            a(i,d)=std::get<FIELDS<MESH_NODE_ATTR<double,3>>::v>(attr.Get_Unchecked(i))[d];
        return result;
    });
}
}

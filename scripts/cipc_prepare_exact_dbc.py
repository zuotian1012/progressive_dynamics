"""Prepare isolated exact moving-DBC variant for the frictionless twisting test."""
import argparse,hashlib,json
from pathlib import Path
from cipc_prepare_pd import prepare,once


def prepare_exact(destination,early_projection=False):
    m=prepare(destination)
    path=destination/'Library/FEM/Shell/IMPLICIT_EULER.h';s=path.read_text()
    begin=s.index('            // if(progress < 0.99')
    end=s.index('\n        if ((resRecord.size() == 3)',begin)
    old=s[begin:end]
    energy_start=old.index('                        Compute_IncPotential<')
    energy_end=old.index('                        if (withCollision && mu > 0)',energy_start)
    energy=old[energy_start:energy_end].strip()
    trial_energy=energy.replace('withCollision, constraintSet','false, constraintSet').replace('Eprev);','exactEnergy);')
    trial_energy='exactReady = '+trial_energy
    injected=r'''            // Exact endpoint mode: penalty iterations only construct a feasible
            // starting point. Accepted timesteps use hard Dirichlet elimination.
            bool exactReady = progress >= T(0.99);
            if (exactReady) {
                if (mu != 0 || tet.size || rod.size() || fiberStiffMult[0] > 0)
                    throw std::runtime_error("Exact DBC variant currently supports frictionless shells only");
                MESH_NODE<T,dim> exactBefore;
                Append_Attribute(X, exactBefore);
                std::vector<T> exactDelta(X.size*dim,T(0));
                DBC.Each([&](int id, auto data) {
                    auto &[dbcI] = data;
                    const auto &x = std::get<0>(X.Get_Unchecked(int(dbcI(0))));
                    for(int d=0;d<dim;++d) exactDelta[int(dbcI(0))*dim+d]=dbcI(d+1)-x(d);
                });
                T exactAlpha=1;
                if(withCollision)
                    Compute_Intersection_Free_StepSize<T,dim,false,elasticIPC>(X,boundaryNode,boundaryEdge,boundaryTri,
                        particle,rod,NNExclusion,codimBNStartInd,DBCb,exactDelta,thickness,exactAlpha);
                exactReady = exactAlpha == T(1);
                if(exactReady) {
                    DBC.Each([&](int id, auto data) {
                        auto &[dbcI]=data;
                        auto &x=std::get<0>(X.Get_Unchecked(int(dbcI(0))));
                        for(int d=0;d<dim;++d) x(d)=dbcI(d+1);
                    });
                    T exactEnergy=0;
                    TRIAL_ENERGY
                    exactReady = exactReady && std::isfinite(exactEnergy);
                }
                if(!exactReady) exactBefore.deep_copy_to(X);
                else if(withCollision) {
                    Compute_Constraint_Set<T,dim,false,elasticIPC>(X,nodeAttr,boundaryNode,boundaryEdge,boundaryTri,
                        particle,rod,NNExclusion,BNArea,BEArea,BTArea,codimBNStartInd,DBCb,dHat2,thickness,false,
                        constraintSet,constraintSetPTEE,stencilInfo);
                }
                // Restore deformation-gradient caches after a rejected trial.
                ENERGY
                Compute_DBC_Energy(X,nodeAttr,DBC,DBCStiff,Eprev);
                printf("EXACT_DBC feasibility %d alpha %.17g\n",int(exactReady),double(exactAlpha));
            }
            if(!exactReady) {
                if(L2Norm < NewtonTol) {
                    if(DBCStiff >= T(1e12))
                        throw std::runtime_error("Exact DBC feasibility continuation exhausted");
                    DBCStiff=std::min(T(1e12),DBCStiff*T(2));
                    ENERGY
                    Compute_DBC_Energy(X,nodeAttr,DBC,DBCStiff,Eprev);
                    printf("EXACT_DBC increased penalty %.17g\n",double(DBCStiff));
                }
                L2Norm=NewtonTol*10;
            }
            else {
                DBCStiff=0;
                resRecord.clear();
                L2Norm=NewtonTol*10;
                fricIterI=0;
                ENERGY
                printf("EXACT_DBC target fixed; restart constrained Newton\n");
            }
        }
'''.replace('TRIAL_ENERGY',trial_energy).replace('ENERGY',energy)
    if early_projection:
        injected=injected.replace('bool exactReady = progress >= T(0.99);','bool exactReady = true; // feasibility, not relative penalty error, decides')
    s=s[:begin]+injected+s[end:]
    marker='    FILE *out = fopen((outputFolder + "/counter.txt").c_str(), "a+");'
    guard=r'''    T exactDBCError=0;
    DBC.Each([&](int id, auto data) {
        auto &[dbcI]=data;
        const auto &x=std::get<0>(X.Get_Unchecked(int(dbcI(0))));
        for(int d=0;d<dim;++d) exactDBCError=std::max(exactDBCError,std::abs(x(d)-dbcI(d+1)));
    });
    printf("EXACT_DBC final_error %.17g\n",double(exactDBCError));
    if(exactDBCError > T(1e-12) || DBCStiff != 0)
        throw std::runtime_error("Exact DBC endpoint not reached");
'''
    s=once(s,marker,guard+'\n'+marker);path.write_text(s)
    name='Library/FEM/Shell/IMPLICIT_EULER.h'
    m.update(variant='pd-cpu-exact-dbc-v3' if early_projection else 'pd-cpu-exact-dbc-v2',projection_attempt='every penalty iterate' if early_projection else 'relative progress >= 99%',penalty_update_tolerance='NewtonTol, not 10*NewtonTol',moving_dbc='feasible_exact_endpoint_then_constrained_newton',exact_dbc_tolerance=1e-12,exact_dbc_scope='frictionless triangle shells')
    m['derived_sha256'][name]=hashlib.sha256(path.read_bytes()).hexdigest()
    (destination/'pd_manifest.json').write_text(json.dumps(m,indent=2))
    return m

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,required=True);p.add_argument('--early-projection',action='store_true');a=p.parse_args()
    print(prepare_exact(a.destination,a.early_projection)['variant'])

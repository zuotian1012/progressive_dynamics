"""Geometry invariants of the native edge-collapse/parameterization pipeline."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from cloth.mesh import grid
from shirt_demo.assets import read_obj
from progressive.prepare_intrinsic import DEFAULT_BUILDER


@unittest.skipUnless(DEFAULT_BUILDER.exists(), 'Build the planar intrinsic builder first')
class IntrinsicPlanarTests(unittest.TestCase):
    def run_builder(self, vertices, faces, targets, locked=False):
        temporary=tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root=Path(temporary.name); source=root/'input.obj'; output=root/'result'
        with source.open('w') as stream:
            for v in vertices: stream.write('v '+' '.join(format(float(a),'.17g') for a in v)+'\n')
            for f in faces: stream.write('f '+' '.join(str(int(a)+1) for a in f)+'\n')
        command=[str(DEFAULT_BUILDER.resolve()),str(source),str(output),*map(str,targets)]
        if locked:command.append('--lock-boundary')
        result=subprocess.run(command,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        return output

    def test_planar_maps_preserve_corners_and_affine_coordinates_at_multiple_scales(self):
        mesh=grid(12)
        base=np.column_stack((mesh.uv-.5,np.zeros(len(mesh.uv))))
        rotation=Rotation.from_rotvec([.37,-.8,.23]).as_matrix()
        for scale in (.001,1.,1000.):
            with self.subTest(scale=scale):
                fine=scale*(base@rotation.T+[.18,-.2,.6])
                folder=self.run_builder(fine,mesh.faces,[180,100])
                previous=fine
                composed=None
                for level in (1,2):
                    coarse, faces=read_obj(folder/f'mesh_{level}.obj')
                    values=np.loadtxt(folder/f'map_{level}.txt',skiprows=1)
                    U=coo_matrix((values[:,2],(values[:,0].astype(int),values[:,1].astype(int))),
                                 shape=(len(previous),len(coarse))).tocsr()
                    np.testing.assert_allclose(U@coarse,previous,atol=1e-10*scale,rtol=0)
                    self.assertGreaterEqual(U.data.min(),0.)
                    composed=U if composed is None else composed@U
                    np.testing.assert_allclose(composed@coarse,fine,atol=1e-10*scale,rtol=0)
                    corners=fine[[0,12,156,168]]
                    self.assertLess(cKDTree(coarse).query(corners)[0].max(),1e-12*scale)
                    # Every boundary vertex remains on the original polygon, without locking all of them.
                    edges=np.sort(faces[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
                    edges,counts=np.unique(edges,axis=0,return_counts=True)
                    ids=np.unique(edges[counts==1])
                    xy=(coarse/scale-[.18,-.2,.6])@rotation
                    self.assertLess(np.min(np.abs(np.abs(xy[ids,:2])-.5),axis=1).max(),1e-11)
                    self.assertLess(len(ids),48)
                    previous=coarse

    def test_locked_boundary_reference(self):
        mesh=grid(12);x=np.column_stack((mesh.uv,np.full(len(mesh.uv),.6)))
        folder=self.run_builder(x,mesh.faces,[180],locked=True)
        coarse,_=read_obj(folder/'mesh_1.obj')
        mask=(mesh.uv==0).any(axis=1)|(mesh.uv==1).any(axis=1)
        self.assertLess(cKDTree(coarse).query(x[mask])[0].max(),1e-14)

    def test_curved_patch_fallback(self):
        mesh=trimesh.creation.icosphere(subdivisions=2,radius=.5)
        folder=self.run_builder(np.asarray(mesh.vertices),np.asarray(mesh.faces),[200])
        coarse,faces=read_obj(folder/'mesh_1.obj')
        self.assertLess(len(faces),len(mesh.faces))
        self.assertTrue(np.isfinite(coarse).all())
        self.assertTrue(trimesh.Trimesh(coarse,faces,process=False).is_watertight)

    def test_curved_open_boundary_fallback(self):
        mesh=grid(12)
        x=np.column_stack((mesh.uv-.5,.06*np.sin(3*mesh.uv[:,0])*np.cos(4*mesh.uv[:,1])))
        folder=self.run_builder(x,mesh.faces,[180])
        coarse,faces=read_obj(folder/'mesh_1.obj')
        self.assertLess(len(faces),len(mesh.faces))
        self.assertTrue(np.isfinite(coarse).all())
        np.testing.assert_allclose(cKDTree(coarse).query(x[[0,12,156,168]])[0],0,atol=1e-14)

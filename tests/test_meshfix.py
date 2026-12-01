import numpy as np
import pytest
from sindre_bind import meshfix


@pytest.fixture
def tetra():
    v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype=float)
    f=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]],dtype=int)
    return v,f


def volume(v,f):
    return np.sum(np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])))/6


def test_flip_preserves_topology(tetra):
    v,f=tetra
    with meshfix.Mesh(v,f) as mesh:
        before=mesh.to_numpy(); mesh.flip_normals(); after=mesh.to_numpy()
        assert len(before[0])==len(after[0]) and len(before[1])==len(after[1])
        assert volume(*before)==pytest.approx(-volume(*after))
        mesh.flip_normals()
        assert volume(*mesh.to_numpy())==pytest.approx(volume(*before))


def test_small_mesh_hole_is_filled(tetra):
    v,f=tetra
    fixed=meshfix.mesh_fix(v,f[:-1],clean=False)
    assert len(fixed[1])>=4
    with meshfix.Mesh(v,f[:-1]) as mesh:
        assert mesh.fill_holes()
        assert not mesh.fill_holes()


def test_default_small_mesh_repair(tetra):
    fixed=meshfix.mesh_fix(*tetra)
    assert len(fixed[1])==4


def test_component_search_and_join():
    # Interior vertex precedes boundary vertices, exercising global index mapping.
    v=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[.5,.5,0],
                [1.2,0,0],[2.2,0,0],[2.2,1,0],[1.2,1,0],[1.7,.5,0]])
    f=np.array([[4,0,1],[4,1,2],[4,2,3],[4,3,0],[9,5,6],[9,6,7],[9,7,8],[9,8,5]])
    with meshfix.Mesh(v,f) as mesh:
        found,a,b,d=mesh.find_closest_boundary_points()
        assert found and d==pytest.approx(.2)
        assert a < 5 <= b
        v0,f0=mesh.to_numpy()
        assert np.linalg.norm(v0[a]-v0[b])==pytest.approx(d)
        assert mesh.join_vertices(a,b)
        v1,f1=mesh.to_numpy()
        assert len(f1)==len(f0)+2
        assert not mesh.find_closest_boundary_points()[0]


def test_single_component_is_not_join_candidate(tetra):
    v,f=tetra
    with meshfix.Mesh(v,f[:-1]) as mesh:
        assert not mesh.find_closest_boundary_points()[0]


@pytest.mark.parametrize('stride',[1,-1])
def test_strided_input(tetra,stride):
    v,f=tetra
    backing=np.zeros((4,6)); backing[:,::2]=v
    with meshfix.Mesh(backing[:,::2],f[stride::stride] if stride==-1 else f) as mesh:
        actual=mesh.to_numpy()
    with meshfix.Mesh(v,(f[stride::stride] if stride==-1 else f).copy()) as mesh:
        expected=mesh.to_numpy()
    assert np.array_equal(actual[0],expected[0]); assert np.array_equal(actual[1],expected[1])


@pytest.mark.parametrize('bad',[-1,4,2**32])
def test_invalid_face_indices(tetra,bad):
    v,f=tetra; f=f.astype(np.int64); f[0,0]=bad
    with pytest.raises(ValueError): meshfix.Mesh(v,f)


@pytest.mark.parametrize('v,f',[(np.empty((0,3)),np.empty((0,3),int)),(np.ones((3,2)),np.array([[0,1,2]])),(np.array([[np.nan,0,0],[1,0,0],[0,1,0]]),np.array([[0,1,2]])),(np.ones((3,3)),np.array([[0,0,2]])),(np.ones((3,3)),np.array([[0.,1.,2.]]))])
def test_invalid_arrays(v,f):
    with pytest.raises(ValueError): meshfix.Mesh(v,f)


@pytest.mark.parametrize('ext',['ply','obj','off','stl'])
def test_file_roundtrip_and_repair(tmp_path,tetra,ext):
    v,f=tetra; src=tmp_path/f'source.{ext}'; dst=tmp_path/f'fixed.{ext}'
    meshfix.save_mesh(v,f[:-1],str(src),ext)
    meshfix.file_fix(str(src),str(dst),ext)
    assert dst.exists()
    a,b=meshfix.load_mesh(str(dst)); assert len(b)>=4


def test_save_failure_and_extension(tmp_path,tetra):
    with pytest.raises(RuntimeError): meshfix.save_mesh(*tetra,str(tmp_path/'missing'/'out.ply'),'ply')
    with pytest.raises(ValueError): meshfix.save_mesh(*tetra,str(tmp_path/'out.xyz'),'xyz')
    with pytest.raises(ValueError): meshfix.save_mesh(*tetra,'','ply')
    meshfix.save_mesh(*tetra,str(tmp_path/'out'),'ply')
    assert (tmp_path/'out.ply').exists()


def test_released_mesh(tetra):
    mesh=meshfix.Mesh(*tetra); mesh.release(); mesh.release()
    with pytest.raises(RuntimeError, match="释放"): mesh.to_numpy()

 
def test_no_repair_preserves_arrays_and_unused_vertices(tetra):
    v, f = tetra
    v = np.vstack([v, [8., 9., 10.]])
    f = f[::-1].copy()
    f[0] = f[0, ::-1]
    a, b = meshfix.mesh_fix(v, f, remove_small=False, fill_holes=False, clean=False)
    np.testing.assert_array_equal(a, v)
    np.testing.assert_array_equal(b, f)
    assert not np.shares_memory(a, v)
    assert not np.shares_memory(b, f)


@pytest.mark.parametrize("ext, content", [
    ("off", "OFF\n4 1 0\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n4 0 1 2 999\n"),
    ("obj", "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 999\n"),
])
def test_malformed_polygon_rejected(tmp_path, ext, content):
    path = tmp_path / ("invalid." + ext)
    path.write_text(content)
    for _ in range(3):
        with pytest.raises(RuntimeError):
            meshfix.load_mesh(str(path))


def test_short_unknown_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "x").write_text("unknown")
    with pytest.raises(RuntimeError):
        meshfix.load_mesh("x")

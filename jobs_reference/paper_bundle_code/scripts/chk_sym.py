import numpy as np
e={'centre_xy':[311.32572268587006,187.11111731375777],'semi_major_px':211.02,'semi_minor_px':162.13,
   'major_axis_xy':[-0.9995908369687979,-0.028603472656621325],'minor_axis_xy':[0.028603472656621325,-0.9995908369687979]}
centre=np.array(e['centre_xy']); major=np.array(e['major_axis_xy']); minor=np.array(e['minor_axis_xy'])
semi=np.array([e['semi_major_px'],e['semi_minor_px']])
basis=np.column_stack([major,minor]); W=basis@np.diag(1.0/semi)@basis.T
rng=np.random.default_rng(0); pts=rng.uniform([0,0],[640,392],size=(4000,2))
off=pts-centre
u=off@W.T; r_sym=np.linalg.norm(u,axis=1)
along=off@major/semi[0]; across=off@minor/semi[1]; r_ring=np.sqrt(along**2+across**2)
print('max |r_symmetric - r_ring| =', float(np.abs(r_sym-r_ring).max()))
print('W symmetric? max|W-W.T| =', float(np.abs(W-W.T).max()))
up=np.array([0.0,-50.0]); print('50 px above centre -> u =', np.round(up@W.T,4), '(u_y<0 means still up)')
side=np.array([50.0,0.0]); print('50 px right of centre -> u =', np.round(side@W.T,4))
# sign/order invariance: flip both eigenvector signs, swap the pair
b2=np.column_stack([-major,-minor]); W2=b2@np.diag(1.0/semi)@b2.T
b3=np.column_stack([minor,major]); W3=b3@np.diag(1.0/semi[::-1])@b3.T
print('sign flip changes W?', float(np.abs(W-W2).max()))
print('swap pair changes W?', float(np.abs(W-W3).max()))

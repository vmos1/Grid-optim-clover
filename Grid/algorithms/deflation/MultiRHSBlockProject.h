/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid 

    Source file: MultiRHSDeflation.h

    Copyright (C) 2023

Author: Peter Boyle <pboyle@bnl.gov>

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License along
    with this program; if not, write to the Free Software Foundation, Inc.,
    51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

    See the full license in the file "LICENSE" in the top level distribution directory
*************************************************************************************/
/*  END LEGAL */
#pragma once

NAMESPACE_BEGIN(Grid);


/* 
   MultiRHS block projection

   Import basis -> nblock x nbasis x  (block x internal) 
   Import vector of fine lattice objects -> nblock x nrhs x (block x internal) 

   => coarse_(nrhs x nbasis )^block = via batched GEMM

//template<class vobj,class CComplex,int nbasis,class VLattice>
//inline void blockProject(Lattice<iVector<CComplex,nbasis > > &coarseData,
//			   const VLattice &fineData,
//			   const VLattice &Basis)
*/

template<class Field>
class MultiRHSBlockProject
{
public:

  typedef typename Field::scalar_type   scalar;
  typedef typename Field::scalar_object scalar_object;
  typedef Field Fermion;

  int nbasis;
  GridBase *coarse_grid;
  GridBase *fine_grid;
  uint64_t block_vol;
  uint64_t fine_vol;
  uint64_t coarse_vol;
  uint64_t words;

  ////////////////////////////////////////////////////////////////////////////
  // Blocking geometry in full local coordinates. Addressing in lSites rather
  // than (lane,oSite) lets the fine and coarse spaces carry different SIMD
  // layouts, so an unvectorised coarse space may block a vectorised fine one.
  ////////////////////////////////////////////////////////////////////////////
  Coordinate fine_ldimensions;
  Coordinate coarse_ldimensions;
  Coordinate block_ldimensions;
  Coordinate fine_simd;
  Coordinate coarse_simd;

  // Row major layout "C" order:
  // BLAS_V[coarse_vol][nbasis][block_vol][words]
  // BLAS_F[coarse_vol][nrhs][block_vol][words]
  // BLAS_C[coarse_vol][nrhs][nbasis]
  /*
   * in Fortran column major notation (cuBlas order)
   *
   * Vxb = [v1(x)][..][vn(x)] ... x coarse vol
   *
   * Fxr = [r1(x)][..][rm(x)] ... x coarse vol
   *
   * Block project:
   * C_br = V^dag F x coarse vol
   *
   * Block promote:
   * F_xr = Vxb Cbr x coarse_vol
   */  
  deviceVector<scalar> BLAS_V;      // words * block_vol * nbasis x coarse_vol 
  deviceVector<scalar> BLAS_F;      // nrhs x fine_vol * words   -- the sources
  deviceVector<scalar> BLAS_C;      // nrhs x coarse_vol * nbasis -- the coarse coeffs

  // Resident device memory this object holds.  deviceVector is not
  // evictable, so this counts against the hard budget, not the cache.
  // Capacity, not size: a call with fewer right-hand sides shrinks the size
  // and frees nothing.
  uint64_t DeviceBytes(void)
  {
    return (uint64_t)(BLAS_V.capacity()+BLAS_F.capacity()+BLAS_C.capacity())*sizeof(scalar)
         + (uint64_t)HalfV.capacity()*sizeof(uint64_t) + (uint64_t)HalfVScale.capacity()*sizeof(float)
         + (uint64_t)HalfVSite.capacity()*sizeof(int32_t);
  }
  // The import/export scratch grows to the largest right-hand-side count
  // any call has used and keeps that capacity.  Setup projects the whole
  // basis in one call, so unless it is released the scratch stays as large
  // as the basis store for the rest of the run.  The next call regrows it
  // to the size that call needs.
  void ReleaseScratch(void)
  {
    deviceVector<scalar>().swap(BLAS_F);
    deviceVector<scalar>().swap(BLAS_C);
    InvalidatePointers();
  }

  // Zero a BLAS buffer with a kernel on the compute stream, in order with the
  // import kernel that fills it next.  acceleratorMemSet waits for the whole
  // device after its memset: one more device-wide wait per project.
  void ZeroOnComputeStream(deviceVector<scalar> &blas)
  {
    scalar *bp = &blas[0];
    uint64_t n = blas.size();
    accelerator_forNB(i, n, 1, { bp[i] = scalar(0.0); });
    acceleratorFenceComputeStream();
  }

  RealD blasNorm2(deviceVector<scalar> &blas)
  {
    scalar ss(0.0);
    std::vector<scalar> tmp(blas.size());
    acceleratorCopyFromDevice(&blas[0],&tmp[0],blas.size()*sizeof(scalar));
    for(int64_t s=0;s<blas.size();s++){
      ss=ss+tmp[s]*adj(tmp[s]);
    }
    coarse_grid->GlobalSum(ss);
    return real(ss);
  }
  
  MultiRHSBlockProject(){};
 ~MultiRHSBlockProject(){ Deallocate(); };
  
  void Deallocate(void)
  {
    nbasis=0;
    coarse_grid=nullptr;
    fine_grid=nullptr;
    fine_vol=0;
    block_vol=0;
    coarse_vol=0;
    words=0;
    // deviceVector is a std::vector with a device allocator, so resize(0)
    // drops the SIZE and keeps the CAPACITY: it returns no device memory at
    // all.  The basis store is nbasis fine vectors (10.9 GB at nbasis 64 on
    // a 48^3x96 Ls=24 rank), so that has to be a real free.  Swap with an
    // empty vector, which destroys the buffer.
    deviceVector<scalar>().swap(BLAS_V);
    deviceVector<scalar>().swap(BLAS_F);
    deviceVector<scalar>().swap(BLAS_C);
    FreeHalfBasis();
    InvalidatePointers();
  }
  // The persistent pointer tables (PersistentPointers) point into BLAS_V/F/C:
  // invalidate whenever a buffer is freed or the geometry changes.  A freed
  // buffer can be reallocated at the same address with a different layout.
  void InvalidatePointers(void)
  {
    deviceVector<scalar *>().swap(pVd);
    deviceVector<scalar *>().swap(pFd);
    deviceVector<scalar *>().swap(pCd);
    ptr_nrhs = -1; ptr_V = ptr_F = ptr_C = nullptr;
  }
  void Allocate(int _nbasis,GridBase *_fgrid,GridBase *_cgrid)
  {
    InvalidatePointers();
    FreeHalfBasis();   // a new basis: the caller imports it into the fp32 store
    nbasis=_nbasis;

    fine_grid=_fgrid;
    coarse_grid=_cgrid;

    fine_vol   = fine_grid->lSites();
    coarse_vol = coarse_grid->lSites();
    block_vol = fine_vol/coarse_vol;

    words = sizeof(scalar_object)/sizeof(scalar);

    int nd = coarse_grid->_ndimension;
    GRID_ASSERT(fine_grid->_ndimension == nd);

    fine_ldimensions.resize(nd);
    coarse_ldimensions.resize(nd);
    block_ldimensions.resize(nd);
    fine_simd   = fine_grid->_simd_layout;
    coarse_simd = coarse_grid->_simd_layout;
    for(int d=0;d<nd;d++){
      GRID_ASSERT(fine_grid->_processors[d] == coarse_grid->_processors[d]);
      fine_ldimensions  [d] = fine_grid->_rdimensions  [d]*fine_grid->_simd_layout  [d];
      coarse_ldimensions[d] = coarse_grid->_rdimensions[d]*coarse_grid->_simd_layout[d];
      block_ldimensions [d] = fine_ldimensions[d]/coarse_ldimensions[d];
      GRID_ASSERT(block_ldimensions[d]*coarse_ldimensions[d] == fine_ldimensions[d]);
    }
    GRID_ASSERT(block_vol == fine_vol/coarse_vol);

    BLAS_V.resize (fine_vol * words * nbasis );
  }

  ////////////////////////////////////////////////////////////////////////////
  // 16-bit storage of the basis (SetHalfBasis).
  //
  // At one right hand side a projection or a promotion is one pass over the
  // basis, and reading it is nearly all of the cost.  Here every basis vector
  // on a block is kept in 16-bit fixed point, real and imaginary parts, with
  // one float scale: element = q * scale, scale = largest |re| or |im| of the
  // vector on the block / 32767.  The fp32 store is freed.  A transfer is one
  // kernel that reads or writes the fine field in place, with no import or
  // export copy around it, and accumulates in float.
  //
  // The elements are rounded to 1/65534 of the vector's largest one on the
  // block: meant for a preconditioner.  Single precision fields, unvectorised
  // coarse fields in mrhs order.  Only the blockProject / blockPromote pair
  // (vector of fine fields, mrhs coarse field) works on it; the others need
  // the fp32 store.  Allocate() brings that back, empty, for a new basis;
  // SetHalfBasis(false) decodes into it.
  ////////////////////////////////////////////////////////////////////////////
  struct alignas(4) HalfComplex { int16_t re, im; };
  bool HalfBasis = false;
  deviceVector<uint64_t> HalfV;       // [coarse_vol][nbasis][block_vol][words], two elements each
  deviceVector<float>    HalfVScale;  // [coarse_vol][nbasis]
  deviceVector<int32_t>  HalfVSite;   // [coarse_vol][block_vol]: where the fine site's scalars start
  int HalfVNsimd = 0;

  void FreeHalfBasis(void)
  {
    deviceVector<uint64_t>().swap(HalfV);
    deviceVector<float>().swap(HalfVScale);
    deviceVector<int32_t>().swap(HalfVSite);
    HalfBasis = false;
  }

  void SetHalfBasis(bool on)
  {
    if ( on == HalfBasis ) return;
    const uint64_t vw   = block_vol*words;
    const uint64_t ncol = coarse_vol*nbasis;
    GRID_ASSERT(sizeof(scalar)==2*sizeof(float));
    GRID_ASSERT(words%2==0);
    if ( !on ) {
      BLAS_V.resize(ncol*vw);
      scalar *V = &BLAS_V[0];
      const HalfComplex *H = (const HalfComplex *)&HalfV[0];
      const float       *S = &HalfVScale[0];
      accelerator_for(e,ncol*vw,1,{
	  const float s = S[e/vw];
	  V[e] = scalar(s*(float)H[e].re,s*(float)H[e].im);
	});
      FreeHalfBasis();
      InvalidatePointers();
      return;
    }
    GRID_ASSERT(BLAS_V.size()==ncol*vw);
    HalfV.resize(ncol*vw/2);
    HalfVScale.resize(ncol);
    {
      const scalar *V = &BLAS_V[0];
      HalfComplex  *H = (HalfComplex *)&HalfV[0];
      float        *S = &HalfVScale[0];
      accelerator_for(c,ncol,1,{
	  const scalar *a = V + c*vw;
	  float m = 0.0f;
	  for(uint64_t e=0;e<vw;e++){
	    const float x = fabsf((float)a[e].real());
	    const float y = fabsf((float)a[e].imag());
	    m = (x > m) ? x : m;
	    m = (y > m) ? y : m;
	  }
	  const float scale = (m > 0.0f) ? m/32767.0f : 1.0f;
	  const float inv   = 1.0f/scale;
	  S[c] = scale;
	  for(uint64_t e=0;e<vw;e++){
	    float x = rintf((float)a[e].real()*inv);
	    float y = rintf((float)a[e].imag()*inv);
	    x = (x > 32767.0f) ? 32767.0f : ((x < -32767.0f) ? -32767.0f : x);
	    y = (y > 32767.0f) ? 32767.0f : ((y < -32767.0f) ? -32767.0f : y);
	    H[c*vw+e].re = (int16_t)x;
	    H[c*vw+e].im = (int16_t)y;
	  }
	});
    }
    // Scalar of the fine field that holds word 0 of block site sb of coarse
    // site sc; word w is w*Nsimd further.
    const int Nsimd = fine_grid->Nsimd();
    const int nd    = coarse_grid->_ndimension;
    std::vector<int32_t> site(fine_vol);
    GRID_ASSERT(fine_vol*words < (uint64_t)std::numeric_limits<int32_t>::max());
    thread_for(sf,fine_grid->oSites(),{
	for(int lane=0;lane<Nsimd;lane++){
	  Coordinate coor_f(nd), coor_l(nd), coor_b(nd), coor_c(nd);
	  Lexicographic::CoorFromIndex(coor_f,sf,fine_grid->_rdimensions);
	  Lexicographic::CoorFromIndex(coor_l,lane,fine_grid->_simd_layout);
	  for(int d=0;d<nd;d++){
	    coor_f[d] += fine_grid->_rdimensions[d]*coor_l[d];
	    coor_b[d]  = coor_f[d]%block_ldimensions[d];
	    coor_c[d]  = coor_f[d]/block_ldimensions[d];
	  }
	  int sc, sb;
	  Lexicographic::IndexFromCoor(coor_c,sc,coarse_ldimensions);
	  Lexicographic::IndexFromCoor(coor_b,sb,block_ldimensions);
	  site[sc*block_vol+sb] = (int32_t)(sf*words*Nsimd+lane);
	}
      });
    HalfVSite.resize(fine_vol);
    acceleratorCopyToDevice((void *)&site[0],(void *)&HalfVSite[0],fine_vol*sizeof(int32_t));
    HalfVNsimd = Nsimd;
    deviceVector<scalar>().swap(BLAS_V);
    InvalidatePointers();
    HalfBasis = true;
    std::cout << GridLogMessage << "MultiRHSBlockProject: basis in 16-bit storage, "
	      << ncol*vw*sizeof(HalfComplex)/1.0e6 << " MB per rank (fp32 freed)" << std::endl;
  }

  // The lanes one thread computes: its own on a GPU, all on a CPU.
  static accelerator_inline void HalfLanes(int n,int &l0,int &l1)
  {
#ifdef GRID_SIMT
    l0 = acceleratorSIMTlane(n);
    l1 = l0+1;
#else
    l0 = 0;
    l1 = n;
#endif
  }

  template<class fobj,class cobj>
  void CheckHalf(std::vector<Lattice<fobj> > &fine,Lattice<cobj> &coarse_mrhs)
  {
    GRID_ASSERT(sizeof(typename fobj::scalar_type)==2*sizeof(float));
    GRID_ASSERT(sizeof(typename cobj::scalar_type)==2*sizeof(float));
    GRID_ASSERT(cobj::Nsimd()==1);
    GRID_ASSERT((uint64_t)coarse_mrhs.Grid()->oSites()==coarse_vol*fine.size());
    for(int v=0;v<(int)fine.size();v++){
      GRID_ASSERT(fobj::Nsimd()==HalfVNsimd);
      for(int d=0;d<coarse_grid->_ndimension;d++)
	GRID_ASSERT(fine[v].Grid()->_rdimensions[d]==fine_grid->_rdimensions[d]);
    }
  }

  // C_b = sum_x conj(V_xb) F_x.  Thread (coarse site, b): each reads its own
  // basis vector in order, two elements at a time, and all share F.
  template<class fobj,class cobj>
  void ProjectHalf(std::vector<Lattice<fobj> > &fine,Lattice<cobj> &coarse_mrhs)
  {
    GRID_TRACE("ProjectHalf");
    typedef typename fobj::scalar_type fscalar;
    typedef typename cobj::scalar_type cscalar;
    CheckHalf(fine,coarse_mrhs);
    const uint64_t nrhs = fine.size();
    const uint64_t bv   = block_vol;
    const uint64_t nw   = words;
    const uint64_t ns   = HalfVNsimd;
    const int      nb   = nbasis;
    const uint64_t *V    = &HalfV[0];
    const float    *S    = &HalfVScale[0];
    const int32_t  *site = &HalfVSite[0];
    autoView(C_v,coarse_mrhs,AcceleratorWrite);
    cscalar *cp = (cscalar *)&C_v[0];
    for(uint64_t v=0;v<nrhs;v++){
      autoView(F_v,fine[v],AcceleratorRead);
      const fscalar *fp = (const fscalar *)&F_v[0];
      accelerator_for(sc,coarse_vol,nb,{
	  int b0, b1;
	  HalfLanes(nb,b0,b1);
	  for(int b=b0;b<b1;b++){
	    const uint64_t *vb = V + (sc*nb+b)*bv*(nw/2);
	    float ar = 0.0f, ai = 0.0f;
	    for(uint64_t sb=0;sb<bv;sb++){
	      const fscalar *f = fp + site[sc*bv+sb];
	      for(uint64_t w=0;w<nw;w+=2){
		const uint64_t u = vb[(sb*nw+w)/2];
		const float r0 = (int16_t)(u      ), i0 = (int16_t)(u>>16);
		const float r1 = (int16_t)(u >> 32), i1 = (int16_t)(u>>48);
		const fscalar f0 = f[w*ns];
		const fscalar f1 = f[(w+1)*ns];
		const float x0 = f0.real(), y0 = f0.imag();
		const float x1 = f1.real(), y1 = f1.imag();
		ar += r0*x0 + i0*y0 + r1*x1 + i1*y1;
		ai += r0*y0 - i0*x0 + r1*y1 - i1*x1;
	      }
	    }
	    const float s = S[sc*nb+b];
	    cp[(sc*nrhs+v)*nb+b] = cscalar(s*ar,s*ai);
	  }
	});
    }
  }

  // F_x = sum_b V_xb C_b.  Thread (coarse site, x): neighbouring threads read
  // neighbouring elements of a basis vector, and a block's threads share C.
  template<class fobj,class cobj>
  void PromoteHalf(std::vector<Lattice<fobj> > &fine,Lattice<cobj> &coarse_mrhs)
  {
    GRID_TRACE("PromoteHalf");
    typedef typename fobj::scalar_type fscalar;
    typedef typename cobj::scalar_type cscalar;
    CheckHalf(fine,coarse_mrhs);
    const uint64_t nrhs = fine.size();
    const uint64_t bv   = block_vol;
    const uint64_t nw   = words;
    const uint64_t vw   = bv*nw;
    const uint64_t ns   = HalfVNsimd;
    const uint64_t nb   = nbasis;
    const int      lanes = (int)(nw*((bv%4==0) ? 4 : 1));
    const HalfComplex *H = (const HalfComplex *)&HalfV[0];
    const float    *S    = &HalfVScale[0];
    const int32_t  *site = &HalfVSite[0];
    autoView(C_v,coarse_mrhs,AcceleratorRead);
    const cscalar *cp = (const cscalar *)&C_v[0];
    for(uint64_t v=0;v<nrhs;v++){
      autoView(F_v,fine[v],AcceleratorWrite);
      fscalar *fp = (fscalar *)&F_v[0];
      accelerator_for(j,coarse_vol*vw/lanes,lanes,{
	  int l0, l1;
	  HalfLanes(lanes,l0,l1);
	  for(int l=l0;l<l1;l++){
	    const uint64_t i  = j*lanes+l;
	    const uint64_t sc = i/vw;
	    const uint64_t x  = i%vw;
	    const HalfComplex *h = H + sc*nb*vw + x;    // basis vector b at h[b*vw]
	    const cscalar     *c = cp + (sc*nrhs+v)*nb;
	    const float       *s = S + sc*nb;
	    float ar = 0.0f, ai = 0.0f;
	    for(uint64_t b=0;b<nb;b++){
	      const HalfComplex q = h[b*vw];
	      const cscalar     z = c[b];
	      const float t  = s[b];
	      const float zr = t*z.real(), zi = t*z.imag();
	      const float qr = q.re, qi = q.im;
	      ar += qr*zr - qi*zi;
	      ai += qr*zi + qi*zr;
	    }
	    fp[site[sc*bv+x/nw] + (x%nw)*ns] = fscalar(ar,ai);
	  }
	});
    }
  }
  ////////////////////////////////////////////////////////////////////////////
  // The fine side is templated on the INCOMING vector object, not fixed to
  // Field.  Field fixes only the STORAGE: the BLAS scalar, the word count and
  // the full local geometry.  Import is already a layout transformation --
  // (oSite,lane) is unpacked to full local coordinates and regathered in
  // block order -- so a precision change costs nothing here, and neither does
  // a different SIMD layout.  That is what lets one projector serve an fp64
  // outer level and an fp32 coarse sector with no second basis store.
  //
  // The full LOCAL dimensions must agree; the SIMD layout and the precision
  // need not.
  ////////////////////////////////////////////////////////////////////////////
  template<class vobj>
  void ImportFineGridVectors(std::vector <Lattice<vobj> > &vecs, deviceVector<scalar> &blas)
  {
    GRID_TRACE("ImportFineGridVectors");
    int nvec = vecs.size();
    typedef typename vobj::scalar_object fine_scalar_object;
    typedef typename vobj::scalar_type   fine_scalar;

    GridBase *fgrid = vecs[0].Grid();
    int _ndimension = coarse_grid->_ndimension;
    for(int d=0;d<_ndimension;d++) GRID_ASSERT(fgrid->_ldimensions[d] == fine_ldimensions[d]);
    GRID_ASSERT(sizeof(fine_scalar_object)/sizeof(fine_scalar) == words);

    uint64_t sz = blas.size();

    ZeroOnComputeStream(blas);

    Coordinate fine_rdimensions = fgrid->_rdimensions;
    Coordinate coarse_l = coarse_ldimensions;
    Coordinate block_l  = block_ldimensions;
    Coordinate fsimd    = fgrid->_simd_layout;
    int64_t bv= block_vol;
    for(int v=0;v<vecs.size();v++){

      //      std::cout << " BlockProjector importing vector"<<v<<" "<<norm2(vecs[v])<<std::endl;
      autoView( fineData   , vecs[v], AcceleratorRead);

      auto blasData_p  = &blas[0];
      auto fineData_p  = &fineData[0];

      int64_t osites = fgrid->oSites();

      // loop over fine sites
      const int Nsimd = vobj::Nsimd();
      GRID_ASSERT(sz == coarse_vol * block_vol * nvec * words);
      uint64_t lwords= words; // local variable for copy in to GPU
      accelerator_for(sf,osites,Nsimd,{
#ifdef GRID_SIMT
        {
	  int lane=acceleratorSIMTlane(Nsimd); // buffer lane
#else
	  for(int lane=0;lane<Nsimd;lane++) {
#endif
	  // One thread per fine site
	  Coordinate coor_f(_ndimension);
	  Coordinate coor_l(_ndimension);
	  Coordinate coor_b(_ndimension);
	  Coordinate coor_c(_ndimension);

	  // Fine (oSite,lane) to full local coor
	  Lexicographic::CoorFromIndex(coor_f,sf,fine_rdimensions);
	  Lexicographic::CoorFromIndex(coor_l,lane,fsimd);
	  for(int d=0;d<_ndimension;d++) coor_f[d] += fine_rdimensions[d]*coor_l[d];

	  for(int d=0;d<_ndimension;d++) coor_b[d] = coor_f[d]%block_l[d];
	  for(int d=0;d<_ndimension;d++) coor_c[d] = coor_f[d]/block_l[d];

	  int sc;// coarse site
	  int sb;// block site
	  Lexicographic::IndexFromCoor(coor_c,sc,coarse_l);
	  Lexicographic::IndexFromCoor(coor_b,sb,block_l);

          fine_scalar_object data = extractLane(lane,fineData[sf]);

	  // BLAS_F[coarse_vol][nvec][block_vol][words]
	  int64_t site = (sc*nvec + v)*bv
	               + sb;

	  //	  GRID_ASSERT(site*lwords<sz);

	  // element-wise: the store may differ in precision from the field
	  const fine_scalar *dp = (const fine_scalar *)&data;
	  for(uint64_t w=0;w<lwords;w++) blasData_p[site*lwords+w] = scalar(dp[w]);
#ifdef GRID_SIMT
	}
#else
	}
#endif
      });
      //      std::cout << " import fine Blas norm "<<blasNorm2(blas)<<std::endl;
      //      std::cout << " BlockProjector imported vector"<<v<<std::endl;
    }
  }
  ////////////////////////////////////////////////////////////////////////////
  // Import direct from multiRHS fine order, avoiding the unpack to a vector
  // of single RHS fields.
  //
  //   fine mrhs grid  : rhs is dimension 0, undistributed, unvectorised
  //   Grid  order     : F[fine_vol][nrhs][words]
  //   BLAS  order     : BLAS_F[lane][coarse_vol][nrhs][block_vol][words]
  //
  // The gather of block_vol from fine_vol, and the transpose of nrhs against
  // block_vol, are the irreducible part: this is not the identity.
  ////////////////////////////////////////////////////////////////////////////
  template<class vobj>
  void ImportFineGridMrhsVectors(Lattice<vobj> &vec_mrhs, deviceVector<scalar> &blas)
  {
    typedef typename vobj::scalar_object fine_scalar_object;
    typedef typename vobj::scalar_type   fine_scalar;

    GridBase *fine_mrhs_grid = vec_mrhs.Grid();
    int _ndimension = coarse_grid->_ndimension;

    GRID_ASSERT(fine_mrhs_grid->_ndimension == _ndimension+1);
    GRID_ASSERT(fine_mrhs_grid->_simd_layout[0] == 1);
    GRID_ASSERT(fine_mrhs_grid->_processors[0] == 1);
    // Full LOCAL dimensions must agree; the SIMD layout and precision need not
    for(int d=0;d<_ndimension;d++){
      GRID_ASSERT(fine_mrhs_grid->_ldimensions[d+1] == fine_ldimensions[d]);
    }
    GRID_ASSERT(sizeof(fine_scalar_object)/sizeof(fine_scalar) == words);
    int nvec = fine_mrhs_grid->_rdimensions[0];   // nrhs

    uint64_t sz = blas.size();
    ZeroOnComputeStream(blas);

    Coordinate fine_mrhs_rdimensions = fine_mrhs_grid->_rdimensions;
    Coordinate fine_rdimensions(_ndimension);
    Coordinate fsimd(_ndimension);
    for(int d=0;d<_ndimension;d++){
      fine_rdimensions[d] = fine_mrhs_grid->_rdimensions[d+1];
      fsimd[d]            = fine_mrhs_grid->_simd_layout[d+1];
    }
    Coordinate coarse_l = coarse_ldimensions;
    Coordinate block_l  = block_ldimensions;
    int64_t bv= block_vol;

    autoView( fineData   , vec_mrhs, AcceleratorRead);
    auto blasData_p  = &blas[0];
    auto fineData_p  = &fineData[0];

    int64_t osites_hi  = fine_mrhs_grid->oSites();  // nvec * osites

    const int Nsimd = vobj::Nsimd();
    GRID_ASSERT(sz == coarse_vol * block_vol * nvec * words);
    uint64_t lwords= words;
    int64_t lnvec = nvec;

    accelerator_for(sfr,osites_hi,Nsimd,{
#ifdef GRID_SIMT
      {
	int lane=acceleratorSIMTlane(Nsimd); // buffer lane
#else
	for(int lane=0;lane<Nsimd;lane++) {
#endif
	  Coordinate coor_hi(_ndimension+1);
	  Coordinate coor_f(_ndimension);
	  Coordinate coor_l(_ndimension);
	  Coordinate coor_b(_ndimension);
	  Coordinate coor_c(_ndimension);

	  // rhs is dimension 0 of the D+1 grid
	  Lexicographic::CoorFromIndex(coor_hi,sfr,fine_mrhs_rdimensions);
	  int v = coor_hi[0];
	  for(int d=0;d<_ndimension;d++) coor_f[d] = coor_hi[d+1];

	  Lexicographic::CoorFromIndex(coor_l,lane,fsimd);
	  for(int d=0;d<_ndimension;d++) coor_f[d] += fine_rdimensions[d]*coor_l[d];

	  for(int d=0;d<_ndimension;d++) coor_b[d] = coor_f[d]%block_l[d];
	  for(int d=0;d<_ndimension;d++) coor_c[d] = coor_f[d]/block_l[d];

	  int sc;// coarse site
	  int sb;// block site
	  Lexicographic::IndexFromCoor(coor_c,sc,coarse_l);
	  Lexicographic::IndexFromCoor(coor_b,sb,block_l);

	  fine_scalar_object data = extractLane(lane,fineData[sfr]);

	  int64_t site = (sc*lnvec + v)*bv
	               + sb;

	  // element-wise: the store may differ in precision from the field
	  const fine_scalar *dp = (const fine_scalar *)&data;
	  for(uint64_t w=0;w<lwords;w++) blasData_p[site*lwords+w] = scalar(dp[w]);
#ifdef GRID_SIMT
      }
#else
      }
#endif
    });
  }

  ////////////////////////////////////////////////////////////////////////////
  // Export direct to multiRHS coarse order.
  //
  //   Grid  order : C[coarse_vol][nrhs][nbasis]
  //   BLAS  order : BLAS_C[lane][coarse_vol][nrhs][nbasis]
  //
  // At Nsimd()==1 these are the same sequence of addresses.
  ////////////////////////////////////////////////////////////////////////////
  template<class vobj>
  void ExportCoarseGridMrhsVectors(Lattice<vobj> &vec_mrhs, deviceVector<scalar> &blas)
  {
    typedef typename vobj::scalar_object coarse_scalar_object;
    typedef typename vobj::scalar_type   coarse_scalar;   // may differ in precision from the BLAS scalar

    GridBase *coarse_mrhs_grid = vec_mrhs.Grid();
    int _ndimension = coarse_grid->_ndimension;

    GRID_ASSERT(coarse_mrhs_grid->_ndimension == _ndimension+1);
    GRID_ASSERT(coarse_mrhs_grid->_simd_layout[0] == 1);
    GRID_ASSERT(coarse_mrhs_grid->_processors[0] == 1);
    for(int d=0;d<_ndimension;d++){
      GRID_ASSERT(coarse_mrhs_grid->_rdimensions[d+1] == coarse_grid->_rdimensions[d]);
      GRID_ASSERT(coarse_mrhs_grid->_simd_layout[d+1] == coarse_grid->_simd_layout[d]);
    }
    int nvec = coarse_mrhs_grid->_rdimensions[0];   // nrhs

    Coordinate coarse_mrhs_rdimensions = coarse_mrhs_grid->_rdimensions;
    Coordinate coarse_rdimensions      = coarse_grid->_rdimensions;
    Coordinate coarse_l = coarse_ldimensions;
    Coordinate csimd    = coarse_simd;

    autoView( coarseData   , vec_mrhs, AcceleratorWrite);
    auto blasData_p    = &blas[0];
    auto coarseData_p  = &coarseData[0];

    int64_t osites    = coarse_grid->oSites();       // D dimensional
    int64_t osites_hi = coarse_mrhs_grid->oSites();  // nvec * osites

    const int Nsimd = vobj::Nsimd();
    uint64_t cwords=sizeof(coarse_scalar_object)/sizeof(coarse_scalar);
    GRID_ASSERT(cwords==nbasis);
    int64_t lnvec = nvec;

    accelerator_for(scr,osites_hi,Nsimd,{
#ifdef GRID_SIMT
      {
	int lane=acceleratorSIMTlane(Nsimd); // buffer lane
#else
	for(int lane=0;lane<Nsimd;lane++) {
#endif
	  Coordinate coor_hi(_ndimension+1);
	  Coordinate coor_l(_ndimension);
	  Coordinate coor_c(_ndimension);

	  Lexicographic::CoorFromIndex(coor_hi,scr,coarse_mrhs_rdimensions);
	  int v = coor_hi[0];
	  for(int d=0;d<_ndimension;d++) coor_c[d] = coor_hi[d+1];

	  Lexicographic::CoorFromIndex(coor_l,lane,csimd);
	  for(int d=0;d<_ndimension;d++) coor_c[d] += coarse_rdimensions[d]*coor_l[d];

	  int sc;
	  Lexicographic::IndexFromCoor(coor_c,sc,coarse_l);

	  int64_t blas_site = (sc*lnvec + v)*cwords;
	  // Element-wise, converting: the BLAS buffer is in the FINE precision,
	  // the coarse field in its own.
	  coarse_scalar_object data;
	  coarse_scalar *dp = (coarse_scalar *)&data;
	  for(uint64_t b=0;b<cwords;b++) dp[b] = coarse_scalar(blasData_p[blas_site+b]);
	  insertLane(lane,coarseData[scr],data);
#ifdef GRID_SIMT
      }
#else
      }
#endif
    });
  }

  ////////////////////////////////////////////////////////////////////////////
  // Reverse directions: BLAS_F -> fine mrhs field, coarse mrhs field -> BLAS_C
  ////////////////////////////////////////////////////////////////////////////
  template<class vobj>
  void ExportFineGridMrhsVectors(Lattice<vobj> &vec_mrhs, deviceVector<scalar> &blas)
  {
    typedef typename vobj::scalar_object fine_scalar_object;
    typedef typename vobj::scalar_type   fine_scalar;

    GridBase *fine_mrhs_grid = vec_mrhs.Grid();
    int _ndimension = coarse_grid->_ndimension;

    GRID_ASSERT(fine_mrhs_grid->_ndimension == _ndimension+1);
    GRID_ASSERT(fine_mrhs_grid->_simd_layout[0] == 1);
    // Full LOCAL dimensions must agree; the SIMD layout and precision need not
    for(int d=0;d<_ndimension;d++){
      GRID_ASSERT(fine_mrhs_grid->_ldimensions[d+1] == fine_ldimensions[d]);
    }
    GRID_ASSERT(sizeof(fine_scalar_object)/sizeof(fine_scalar) == words);
    int nvec = fine_mrhs_grid->_rdimensions[0];

    Coordinate fine_mrhs_rdimensions = fine_mrhs_grid->_rdimensions;
    Coordinate fine_rdimensions(_ndimension);
    Coordinate fsimd(_ndimension);
    for(int d=0;d<_ndimension;d++){
      fine_rdimensions[d] = fine_mrhs_grid->_rdimensions[d+1];
      fsimd[d]            = fine_mrhs_grid->_simd_layout[d+1];
    }
    Coordinate coarse_l = coarse_ldimensions;
    Coordinate block_l  = block_ldimensions;
    int64_t bv= block_vol;

    autoView( fineData   , vec_mrhs, AcceleratorWrite);
    auto blasData_p  = &blas[0];
    auto fineData_p  = &fineData[0];

    int64_t osites_hi  = fine_mrhs_grid->oSites();

    const int Nsimd = vobj::Nsimd();
    uint64_t lwords= words;
    int64_t lnvec = nvec;

    accelerator_for(sfr,osites_hi,Nsimd,{
#ifdef GRID_SIMT
      {
	int lane=acceleratorSIMTlane(Nsimd);
#else
	for(int lane=0;lane<Nsimd;lane++) {
#endif
	  Coordinate coor_hi(_ndimension+1);
	  Coordinate coor_f(_ndimension);
	  Coordinate coor_l(_ndimension);
	  Coordinate coor_b(_ndimension);
	  Coordinate coor_c(_ndimension);

	  Lexicographic::CoorFromIndex(coor_hi,sfr,fine_mrhs_rdimensions);
	  int v = coor_hi[0];
	  for(int d=0;d<_ndimension;d++) coor_f[d] = coor_hi[d+1];

	  Lexicographic::CoorFromIndex(coor_l,lane,fsimd);
	  for(int d=0;d<_ndimension;d++) coor_f[d] += fine_rdimensions[d]*coor_l[d];

	  for(int d=0;d<_ndimension;d++) coor_b[d] = coor_f[d]%block_l[d];
	  for(int d=0;d<_ndimension;d++) coor_c[d] = coor_f[d]/block_l[d];

	  int sc,sb;
	  Lexicographic::IndexFromCoor(coor_c,sc,coarse_l);
	  Lexicographic::IndexFromCoor(coor_b,sb,block_l);

	  int64_t site = (sc*lnvec + v)*bv
	               + sb;

	  // element-wise: the store may differ in precision from the field
	  fine_scalar_object data;
	  fine_scalar *dp = (fine_scalar *)&data;
	  for(uint64_t w=0;w<lwords;w++) dp[w] = fine_scalar(blasData_p[site*lwords+w]);
	  insertLane(lane,fineData[sfr],data);
#ifdef GRID_SIMT
      }
#else
      }
#endif
    });
  }

  template<class vobj>
  void ImportCoarseGridMrhsVectors(Lattice<vobj> &vec_mrhs, deviceVector<scalar> &blas)
  {
    typedef typename vobj::scalar_object coarse_scalar_object;
    typedef typename vobj::scalar_type   coarse_scalar;   // may differ in precision from the BLAS scalar

    GridBase *coarse_mrhs_grid = vec_mrhs.Grid();
    int _ndimension = coarse_grid->_ndimension;

    GRID_ASSERT(coarse_mrhs_grid->_ndimension == _ndimension+1);
    GRID_ASSERT(coarse_mrhs_grid->_simd_layout[0] == 1);
    for(int d=0;d<_ndimension;d++){
      GRID_ASSERT(coarse_mrhs_grid->_rdimensions[d+1] == coarse_grid->_rdimensions[d]);
      GRID_ASSERT(coarse_mrhs_grid->_simd_layout[d+1] == coarse_grid->_simd_layout[d]);
    }
    int nvec = coarse_mrhs_grid->_rdimensions[0];

    Coordinate coarse_mrhs_rdimensions = coarse_mrhs_grid->_rdimensions;
    Coordinate coarse_rdimensions      = coarse_grid->_rdimensions;
    Coordinate coarse_l = coarse_ldimensions;
    Coordinate csimd    = coarse_simd;

    autoView( coarseData   , vec_mrhs, AcceleratorRead);
    auto blasData_p    = &blas[0];
    auto coarseData_p  = &coarseData[0];

    int64_t osites    = coarse_grid->oSites();
    int64_t osites_hi = coarse_mrhs_grid->oSites();

    const int Nsimd = vobj::Nsimd();
    uint64_t cwords=sizeof(coarse_scalar_object)/sizeof(coarse_scalar);
    GRID_ASSERT(cwords==nbasis);
    int64_t lnvec = nvec;

    accelerator_for(scr,osites_hi,Nsimd,{
#ifdef GRID_SIMT
      {
	int lane=acceleratorSIMTlane(Nsimd);
#else
	for(int lane=0;lane<Nsimd;lane++) {
#endif
	  Coordinate coor_hi(_ndimension+1);
	  Coordinate coor_l(_ndimension);
	  Coordinate coor_c(_ndimension);

	  Lexicographic::CoorFromIndex(coor_hi,scr,coarse_mrhs_rdimensions);
	  int v = coor_hi[0];
	  for(int d=0;d<_ndimension;d++) coor_c[d] = coor_hi[d+1];

	  Lexicographic::CoorFromIndex(coor_l,lane,csimd);
	  for(int d=0;d<_ndimension;d++) coor_c[d] += coarse_rdimensions[d]*coor_l[d];

	  int sc;
	  Lexicographic::IndexFromCoor(coor_c,sc,coarse_l);

	  coarse_scalar_object data = extractLane(lane,coarseData[scr]);

	  int64_t blas_site = (sc*lnvec + v)*cwords;
	  const coarse_scalar *dp = (const coarse_scalar *)&data;
	  for(uint64_t b=0;b<cwords;b++) blasData_p[blas_site+b] = scalar(dp[b]);
#ifdef GRID_SIMT
      }
#else
      }
#endif
    });
  }

  template<class vobj>
  void ExportFineGridVectors(std::vector <Lattice<vobj> > &vecs, deviceVector<scalar> &blas)
  {
    GRID_TRACE("ExportFineGridVectors");
    typedef typename vobj::scalar_object fine_scalar_object;
    typedef typename vobj::scalar_type   fine_scalar;

    int nvec = vecs.size();

    GridBase *fgrid = vecs[0].Grid();
    int _ndimension = coarse_grid->_ndimension;
    // Full LOCAL dimensions must agree; the SIMD layout and precision need not
    for(int d=0;d<_ndimension;d++) GRID_ASSERT(fgrid->_ldimensions[d] == fine_ldimensions[d]);
    GRID_ASSERT(sizeof(fine_scalar_object)/sizeof(fine_scalar) == words);

    Coordinate fine_rdimensions = fgrid->_rdimensions;
    Coordinate coarse_l = coarse_ldimensions;
    Coordinate block_l  = block_ldimensions;
    Coordinate fsimd    = fgrid->_simd_layout;

    //    std::cout << " export fine Blas norm "<<blasNorm2(blas)<<std::endl;

    int64_t bv= block_vol;
    for(int v=0;v<vecs.size();v++){

      autoView( fineData   , vecs[v], AcceleratorWrite);

      auto blasData_p  = &blas[0];
      auto fineData_p    = &fineData[0];

      int64_t osites = fgrid->oSites();
      uint64_t lwords = words;
      //      std::cout << " Nsimd is "<<vobj::Nsimd() << std::endl;
      //      std::cout << " lwords is "<<lwords << std::endl;
      //      std::cout << " sizeof(scalar_object) is "<<sizeof(scalar_object) << std::endl;
      // loop over fine sites
      accelerator_for(sf,osites,vobj::Nsimd(),{
      
#ifdef GRID_SIMT
        {
	  int lane=acceleratorSIMTlane(vobj::Nsimd()); // buffer lane
#else
	  for(int lane=0;lane<vobj::Nsimd();lane++) {
#endif
	  // One thread per fine site
	  Coordinate coor_f(_ndimension);
	  Coordinate coor_l(_ndimension);
	  Coordinate coor_b(_ndimension);
	  Coordinate coor_c(_ndimension);

	  Lexicographic::CoorFromIndex(coor_f,sf,fine_rdimensions);
	  Lexicographic::CoorFromIndex(coor_l,lane,fsimd);
	  for(int d=0;d<_ndimension;d++) coor_f[d] += fine_rdimensions[d]*coor_l[d];

	  for(int d=0;d<_ndimension;d++) coor_b[d] = coor_f[d]%block_l[d];
	  for(int d=0;d<_ndimension;d++) coor_c[d] = coor_f[d]/block_l[d];

	  int sc;
	  int sb;
	  Lexicographic::IndexFromCoor(coor_c,sc,coarse_l);
	  Lexicographic::IndexFromCoor(coor_b,sb,block_l);

	  // BLAS_F[coarse_vol][nvec][block_vol][words]
	  int64_t site = (sc*nvec + v)*bv
	               + sb;

	  // element-wise: the store may differ in precision from the field
	  fine_scalar_object data;
	  fine_scalar *dp = (fine_scalar *)&data;
	  for(uint64_t w=0;w<lwords;w++) dp[w] = fine_scalar(blasData_p[site*lwords+w]);

	  insertLane(lane,fineData[sf],data);
#ifdef GRID_SIMT
	}
#else
	}
#endif
      });
    }
  }
  template<class vobj>
  void ImportCoarseGridVectors(std::vector <Lattice<vobj> > &vecs, deviceVector<scalar> &blas)
  {
    GRID_TRACE("ImportCoarseGridVectors");
    int nvec = vecs.size();
    typedef typename vobj::scalar_object coarse_scalar_object;
    typedef typename vobj::scalar_type   coarse_scalar;   // may differ in precision from the BLAS scalar

    //    std::cout << " BlockProjector importing "<<nvec<< " coarse grid vectors" <<std::endl;

    GRID_ASSERT(vecs[0].Grid()==coarse_grid);

    int _ndimension = coarse_grid->_ndimension;

    uint64_t sz = blas.size();

    Coordinate coarse_rdimensions = coarse_grid->_rdimensions;
    Coordinate coarse_l = coarse_ldimensions;
    Coordinate csimd    = coarse_simd;

    for(int v=0;v<vecs.size();v++){

      //      std::cout << " BlockProjector importing coarse vector"<<v<<" "<<norm2(vecs[v])<<std::endl;
      autoView( coarseData   , vecs[v], AcceleratorRead);

      auto blasData_p  = &blas[0];
      auto coarseData_p  = &coarseData[0];

      int64_t osites = coarse_grid->oSites();

      // loop over fine sites
      const int Nsimd = vobj::Nsimd();
      uint64_t cwords=sizeof(coarse_scalar_object)/sizeof(coarse_scalar);
      GRID_ASSERT(cwords==nbasis);
      
      accelerator_for(sc,osites,Nsimd,{
#ifdef GRID_SIMT
        {
	  int lane=acceleratorSIMTlane(Nsimd); // buffer lane
#else
	  for(int lane=0;lane<Nsimd;lane++) {
#endif
           // C_br per site
	    Coordinate coor_c(_ndimension);
	    Coordinate coor_l(_ndimension);
	    Lexicographic::CoorFromIndex(coor_c,sc,coarse_rdimensions);
	    Lexicographic::CoorFromIndex(coor_l,lane,csimd);
	    for(int d=0;d<_ndimension;d++) coor_c[d] += coarse_rdimensions[d]*coor_l[d];

	    int scl;
	    Lexicographic::IndexFromCoor(coor_c,scl,coarse_l);

	    int64_t blas_site = (scl*nvec + v)*cwords;

	    coarse_scalar_object data = extractLane(lane,coarseData[sc]);

	    const coarse_scalar *dp = (const coarse_scalar *)&data;
	    for(uint64_t b=0;b<cwords;b++) blasData_p[blas_site+b] = scalar(dp[b]);
#ifdef GRID_SIMT
	}
#else
	}
#endif
      });
      //      std::cout << " import coarsee Blas norm "<<blasNorm2(blas)<<std::endl;
    }
  }
  template<class vobj>
  void ExportCoarseGridVectors(std::vector <Lattice<vobj> > &vecs, deviceVector<scalar> &blas)
  {
    GRID_TRACE("ExportCoarseGridVectors");
    int nvec = vecs.size();
    typedef typename vobj::scalar_object coarse_scalar_object;
    typedef typename vobj::scalar_type   coarse_scalar;   // may differ in precision from the BLAS scalar
    //    std::cout << GridLogMessage<<" BlockProjector exporting "<<nvec<< " coarse grid vectors" <<std::endl;

    GRID_ASSERT(vecs[0].Grid()==coarse_grid);

    int _ndimension = coarse_grid->_ndimension;
    
    uint64_t sz = blas.size();

    Coordinate coarse_rdimensions = coarse_grid->_rdimensions;
    Coordinate coarse_l = coarse_ldimensions;
    Coordinate csimd    = coarse_simd;

    //    std::cout << " export coarsee Blas norm "<<blasNorm2(blas)<<std::endl;
    for(int v=0;v<vecs.size();v++){

      //  std::cout << " BlockProjector exporting coarse vector"<<v<<std::endl;
      autoView( coarseData   , vecs[v], AcceleratorWrite);

      auto blasData_p  = &blas[0];
      auto coarseData_p  = &coarseData[0];

      int64_t osites = coarse_grid->oSites();

      // loop over fine sites
      const int Nsimd = vobj::Nsimd();
      uint64_t cwords=sizeof(coarse_scalar_object)/sizeof(coarse_scalar);
      GRID_ASSERT(cwords==nbasis);
      
      accelerator_for(sc,osites,Nsimd,{
	  // Wrap in a macro "FOR_ALL_LANES(lane,{ ... });
#ifdef GRID_SIMT
        {
	  int lane=acceleratorSIMTlane(Nsimd); // buffer lane
#else
	  for(int lane=0;lane<Nsimd;lane++) {
#endif
	    Coordinate coor_c(_ndimension);
	    Coordinate coor_l(_ndimension);
	    Lexicographic::CoorFromIndex(coor_c,sc,coarse_rdimensions);
	    Lexicographic::CoorFromIndex(coor_l,lane,csimd);
	    for(int d=0;d<_ndimension;d++) coor_c[d] += coarse_rdimensions[d]*coor_l[d];

	    int scl;
	    Lexicographic::IndexFromCoor(coor_c,scl,coarse_l);

	    int64_t blas_site = (scl*nvec + v)*cwords;
	    coarse_scalar_object data;
	    coarse_scalar *dp = (coarse_scalar *)&data;
	    for(uint64_t b=0;b<cwords;b++) dp[b] = coarse_scalar(blasData_p[blas_site+b]);
	    insertLane(lane,coarseData[sc],data);
#ifdef GRID_SIMT
	}
#else
	}
#endif
      });
    }
  }
  template<class fobj>
  void ImportBasis(std::vector < Lattice<fobj> > &vecs)
  {
    //    std::cout << " BlockProjector Import basis size "<<vecs.size()<<std::endl;
    GRID_ASSERT(!HalfBasis);
    ImportFineGridVectors(vecs,BLAS_V);
  }

  template<class fobj,class cobj>
  void blockProject(std::vector<Lattice<fobj> > &fine,std::vector< Lattice<cobj> > & coarse)
  {
    GRID_TRACE("BlockProject");
    int nrhs=fine.size();
    int _nbasis = sizeof(typename cobj::scalar_object)/sizeof(typename cobj::scalar_type);
    //    std::cout << "blockProject nbasis " <<nbasis<<" " << _nbasis<<std::endl;
    GRID_ASSERT(nbasis==_nbasis);
    
    BLAS_F.resize (fine_vol * words * nrhs );
    BLAS_C.resize (coarse_vol * nbasis * nrhs );

    /////////////////////////////////////////////
    // Copy in the multi-rhs sources to same data layout
    /////////////////////////////////////////////
    //    std::cout << "BlockProject import fine"<<std::endl;
    ImportFineGridVectors(fine,BLAS_F);

    // The pointer tables persist (PersistentPointers): rebuilt only when nrhs
    // or a buffer's base address changes.
    PersistentPointers(nrhs);
    deviceVector<scalar *> &Vd = pVd, &Fd = pFd, &Cd = pCd;

    GridBLAS BLAS;

    //    std::cout << "BlockProject BLAS"<<std::endl;
    int64_t vw = block_vol * words;
    /////////////////////////////////////////
    // C_br = V^dag R
    /////////////////////////////////////////
    BLAS.gemmBatched(GridBLAS_OP_C,GridBLAS_OP_N, 
    		     nbasis,nrhs,vw,
		     scalar(1.0),
		     Vd,
		     Fd,
		     scalar(0.0),  // wipe out C
		     Cd);
    BLAS.synchronise();
    //    std::cout << "BlockProject done"<<std::endl;
    ExportCoarseGridVectors(coarse, BLAS_C);
    //    std::cout << "BlockProject done"<<std::endl;

  }

  template<class fobj,class cobj>
  void blockPromote(std::vector<Lattice<fobj> > &fine,std::vector<Lattice<cobj> > & coarse)
  {
    GRID_TRACE("BlockPromote");
    int nrhs=fine.size();
    int _nbasis = sizeof(typename cobj::scalar_object)/sizeof(typename cobj::scalar_type);
    GRID_ASSERT(nbasis==_nbasis);
    
    BLAS_F.resize (fine_vol * words * nrhs );
    BLAS_C.resize (coarse_vol * nbasis * nrhs );

    ImportCoarseGridVectors(coarse, BLAS_C);

    GridBLAS BLAS;

    // The pointer tables persist (PersistentPointers): rebuilt only when nrhs
    // or a buffer's base address changes.
    PersistentPointers(nrhs);
    deviceVector<scalar *> &Vd = pVd, &Fd = pFd, &Cd = pCd;

    /////////////////////////////////////////
    // Block promote:
    // F_xr = Vxb Cbr (x coarse_vol)
    /////////////////////////////////////////

    int64_t vw = block_vol * words;
    BLAS.gemmBatched(GridBLAS_OP_N,GridBLAS_OP_N, 
    		     vw,nrhs,nbasis,
		     scalar(1.0),
		     Vd,
		     Cd,
		     scalar(0.0),  // wipe out C
		     Fd);
    BLAS.synchronise();
    //    std::cout << " blas call done"<<std::endl;
    
    ExportFineGridVectors(fine, BLAS_F);
    //    std::cout << " exported "<<std::endl;
  }

  ////////////////////////////////////////////////////////////////////////////
  // multiRHS ordered interfaces.  The GEMM is identical; only the import and
  // export differ, so those are the whole of the layout question.
  ////////////////////////////////////////////////////////////////////////////
  template<class fobj,class cobj>
  void blockProject(Lattice<fobj> &fine_mrhs,Lattice<cobj> &coarse_mrhs)
  {
    GRID_TRACE("BlockProjectMrhs");
    int nrhs = fine_mrhs.Grid()->_rdimensions[0];
    int _nbasis = sizeof(typename cobj::scalar_object)/sizeof(typename cobj::scalar_type);
    GRID_ASSERT(nbasis==_nbasis);
    GRID_ASSERT(coarse_mrhs.Grid()->_rdimensions[0]==nrhs);

    BLAS_F.resize (fine_vol * words * nrhs );
    BLAS_C.resize (coarse_vol * nbasis * nrhs );

    ImportFineGridMrhsVectors(fine_mrhs,BLAS_F);
    ProjectBLAS(nrhs);
    ExportCoarseGridMrhsVectors(coarse_mrhs,BLAS_C);
  }

  template<class fobj,class cobj>
  void blockPromote(Lattice<fobj> &fine_mrhs,Lattice<cobj> &coarse_mrhs)
  {
    GRID_TRACE("BlockPromoteMrhs");
    int nrhs = fine_mrhs.Grid()->_rdimensions[0];
    int _nbasis = sizeof(typename cobj::scalar_object)/sizeof(typename cobj::scalar_type);
    GRID_ASSERT(nbasis==_nbasis);
    GRID_ASSERT(coarse_mrhs.Grid()->_rdimensions[0]==nrhs);

    BLAS_F.resize (fine_vol * words * nrhs );
    BLAS_C.resize (coarse_vol * nbasis * nrhs );

    ImportCoarseGridMrhsVectors(coarse_mrhs,BLAS_C);
    PromoteBLAS(nrhs);
    ExportFineGridMrhsVectors(fine_mrhs,BLAS_F);
  }

  ////////////////////////////////////////////////////////////////////////////
  // Mixed orderings. A single RHS fine operator produces a vector of fine
  // fields with no packing; the coarse side is still wanted in mrhs order.
  ////////////////////////////////////////////////////////////////////////////
  template<class fobj,class cobj>
  void blockProject(std::vector<Lattice<fobj> > &fine,Lattice<cobj> &coarse_mrhs)
  {
    GRID_TRACE("BlockProjectMixed");
    int nrhs = fine.size();
    int _nbasis = sizeof(typename cobj::scalar_object)/sizeof(typename cobj::scalar_type);
    GRID_ASSERT(nbasis==_nbasis);
    GRID_ASSERT(coarse_mrhs.Grid()->_rdimensions[0]==nrhs);
    if ( HalfBasis ) { ProjectHalf(fine,coarse_mrhs); return; }

    BLAS_F.resize (fine_vol * words * nrhs );
    BLAS_C.resize (coarse_vol * nbasis * nrhs );

    ImportFineGridVectors(fine,BLAS_F);
    ProjectBLAS(nrhs);
    ExportCoarseGridMrhsVectors(coarse_mrhs,BLAS_C);
  }

  template<class fobj,class cobj>
  void blockProject(Lattice<fobj> &fine_mrhs,std::vector< Lattice<cobj> > &coarse)
  {
    GRID_TRACE("BlockProjectMixed");
    int nrhs = fine_mrhs.Grid()->_rdimensions[0];
    int _nbasis = sizeof(typename cobj::scalar_object)/sizeof(typename cobj::scalar_type);
    GRID_ASSERT(nbasis==_nbasis);
    GRID_ASSERT(coarse.size()==nrhs);

    BLAS_F.resize (fine_vol * words * nrhs );
    BLAS_C.resize (coarse_vol * nbasis * nrhs );

    ImportFineGridMrhsVectors(fine_mrhs,BLAS_F);
    ProjectBLAS(nrhs);
    ExportCoarseGridVectors(coarse,BLAS_C);
  }

  template<class fobj,class cobj>
  void blockPromote(std::vector<Lattice<fobj> > &fine,Lattice<cobj> &coarse_mrhs)
  {
    GRID_TRACE("BlockPromoteMixed");
    int nrhs = fine.size();
    int _nbasis = sizeof(typename cobj::scalar_object)/sizeof(typename cobj::scalar_type);
    GRID_ASSERT(nbasis==_nbasis);
    GRID_ASSERT(coarse_mrhs.Grid()->_rdimensions[0]==nrhs);
    if ( HalfBasis ) { PromoteHalf(fine,coarse_mrhs); return; }

    BLAS_F.resize (fine_vol * words * nrhs );
    BLAS_C.resize (coarse_vol * nbasis * nrhs );

    ImportCoarseGridMrhsVectors(coarse_mrhs,BLAS_C);
    PromoteBLAS(nrhs);
    ExportFineGridVectors(fine,BLAS_F);
  }

  template<class fobj,class cobj>
  void blockPromote(Lattice<fobj> &fine_mrhs,std::vector< Lattice<cobj> > &coarse)
  {
    GRID_TRACE("BlockPromoteMixed");
    int nrhs = fine_mrhs.Grid()->_rdimensions[0];
    int _nbasis = sizeof(typename cobj::scalar_object)/sizeof(typename cobj::scalar_type);
    GRID_ASSERT(nbasis==_nbasis);
    GRID_ASSERT(coarse.size()==nrhs);

    BLAS_F.resize (fine_vol * words * nrhs );
    BLAS_C.resize (coarse_vol * nbasis * nrhs );

    ImportCoarseGridVectors(coarse,BLAS_C);
    PromoteBLAS(nrhs);
    ExportFineGridMrhsVectors(fine_mrhs,BLAS_F);
  }

  ////////////////////////////////////////////////////////////////////////////
  // Pointer tables and the batched GEMM, shared by both orderings
  ////////////////////////////////////////////////////////////////////////////
  ////////////////////////////////////////////////////////////////////////////
  // Persistent pointer tables for the batched GEMMs.  Built per call they were
  // three device allocations and frees per project or promote (thousands per
  // multigrid solve, missing the allocation cache).  The pointers depend only
  // on nrhs and on the BLAS_V/F/C base addresses, so the tables are rebuilt
  // only when one of those changes (a resize that reallocates moves a base).
  ////////////////////////////////////////////////////////////////////////////
  deviceVector<scalar *> pVd, pFd, pCd;
  int    ptr_nrhs = -1;
  scalar *ptr_V = nullptr, *ptr_F = nullptr, *ptr_C = nullptr;
  void PersistentPointers(int nrhs)
  {
    GRID_ASSERT(!HalfBasis);   // the fp32 basis is not kept: SetHalfBasis(false) first
    scalar *V = BLAS_V.size() ? &BLAS_V[0] : nullptr;
    scalar *F = BLAS_F.size() ? &BLAS_F[0] : nullptr;
    scalar *C = BLAS_C.size() ? &BLAS_C[0] : nullptr;
    if ( ptr_nrhs == nrhs && ptr_V == V && ptr_F == F && ptr_C == C
	 && (int64_t)pVd.size() == (int64_t)coarse_vol ) return;
    pVd.resize(coarse_vol); pFd.resize(coarse_vol); pCd.resize(coarse_vol);
    BLASPointers(nrhs,pVd,pFd,pCd);
    ptr_nrhs = nrhs; ptr_V = V; ptr_F = F; ptr_C = C;
  }

  void BLASPointers(int nrhs,
		    deviceVector<scalar *> &Vd,
		    deviceVector<scalar *> &Fd,
		    deviceVector<scalar *> &Cd)
  {
    // ONE bulk transfer per table.  acceleratorPut is a *synchronous* 8-byte
    // hipMemcpy, so the elementwise form emitted 3*coarse_vol of them per call:
    // a traced run showed 272k hipMemcpy calls costing 4.5 s of API time to move
    // 0.7 s worth of bytes.  Same fix as BatchedBlas.h's staging rewrite.
    if ( coarse_vol ) {
      std::vector<scalar *> hVd(coarse_vol), hFd(coarse_vol), hCd(coarse_vol);
      for(int c=0;c<coarse_vol;c++){
	hVd[c] = & BLAS_V[c*nbasis*block_vol*words];
	hFd[c] = & BLAS_F[c*nrhs*block_vol*words];
	hCd[c] = & BLAS_C[c*nrhs*nbasis];
      }
      acceleratorCopyToDevice(&hVd[0],&Vd[0],coarse_vol*sizeof(scalar *));
      acceleratorCopyToDevice(&hFd[0],&Fd[0],coarse_vol*sizeof(scalar *));
      acceleratorCopyToDevice(&hCd[0],&Cd[0],coarse_vol*sizeof(scalar *));
    }
  }

  // C_br = V^dag F
  void ProjectBLAS(int nrhs)
  {
    GRID_TRACE("ProjectBLAS");
    PersistentPointers(nrhs);
    deviceVector<scalar *> &Vd = pVd, &Fd = pFd, &Cd = pCd;

    GridBLAS BLAS;
    int64_t vw = block_vol * words;
    BLAS.gemmBatched(GridBLAS_OP_C,GridBLAS_OP_N,
		     nbasis,nrhs,vw,
		     scalar(1.0),
		     Vd,
		     Fd,
		     scalar(0.0),  // wipe out C
		     Cd);
    // Every caller exports C with a kernel on the GEMM's stream next, so
    // stream order suffices: no device-wide synchronise().
    BLAS.streamOrdered();
  }

  // F_xr = Vxb Cbr
  void PromoteBLAS(int nrhs)
  {
    GRID_TRACE("PromoteBLAS");
    PersistentPointers(nrhs);
    deviceVector<scalar *> &Vd = pVd, &Fd = pFd, &Cd = pCd;

    GridBLAS BLAS;
    int64_t vw = block_vol * words;
    BLAS.gemmBatched(GridBLAS_OP_N,GridBLAS_OP_N,
		     vw,nrhs,nbasis,
		     scalar(1.0),
		     Vd,
		     Cd,
		     scalar(0.0),  // wipe out F
		     Fd);
    BLAS.streamOrdered();   // as ProjectBLAS: the export of F follows on the stream
  }
};

NAMESPACE_END(Grid);

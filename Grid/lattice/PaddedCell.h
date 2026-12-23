/*************************************************************************************
    Grid physics library, www.github.com/paboyle/Grid 

    Source file: ./lib/lattice/PaddedCell.h

    Copyright (C) 2019

Author: Peter Boyle pboyle@bnl.gov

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

#include<Grid/cshift/Cshift.h>

NAMESPACE_BEGIN(Grid);

//Allow the user to specify how the C-shift is performed, e.g. to respect the appropriate boundary conditions
template<typename vobj>
struct CshiftImplBase{
  virtual Lattice<vobj> Cshift(const Lattice<vobj> &in, int dir, int shift) const = 0;
  virtual ~CshiftImplBase(){}
};
template<typename vobj>
struct CshiftImplDefault: public CshiftImplBase<vobj>{
  Lattice<vobj> Cshift(const Lattice<vobj> &in, int dir, int shift) const override{ return Grid::Cshift(in,dir,shift); }
};
template<typename Gimpl>
struct CshiftImplGauge: public CshiftImplBase<typename Gimpl::GaugeLinkField::vector_object>{
  typename Gimpl::GaugeLinkField Cshift(const typename Gimpl::GaugeLinkField &in, int dir, int shift) const override{ return Gimpl::CshiftLink(in,dir,shift); }
};  


/*
 *
 * TODO: 
 *  -- address elementsof vobj via thread block in Scatter/Gather
 *  -- overlap comms with motion in Face_exchange
 *
 */

template<class vobj> inline void ScatterSlice(const deviceVector<vobj> &buf,
					      Lattice<vobj> &lat,
					      int x,
					      int dim,
					      int offset=0)
{
  const int Nsimd=vobj::Nsimd();
  typedef typename vobj::scalar_object sobj;
  typedef typename vobj::scalar_type scalar_type;
  typedef typename vobj::vector_type vector_type;

  GridBase *grid = lat.Grid();
  Coordinate simd = grid->_simd_layout;
  int Nd          = grid->Nd();
  int block       = grid->_slice_block[dim];
  int stride      = grid->_slice_stride[dim];
  int nblock      = grid->_slice_nblock[dim];
  int rd          = grid->_rdimensions[dim];

  int ox = x%rd;
  int ix = x/rd;

  int isites = 1; for(int d=0;d<Nd;d++) if( d!=dim) isites*=simd[d];

  Coordinate rsimd= simd;  rsimd[dim]=1; // maybe reduce Nsimd

  int rNsimd = 1; for(int d=0;d<Nd;d++) rNsimd*=rsimd[d];
  int rNsimda= Nsimd/simd[dim]; // should be equal
  GRID_ASSERT(rNsimda==rNsimd);
  int face_ovol=block*nblock;

  //  GRID_ASSERT(buf.size()==face_ovol*rNsimd);

  /*This will work GPU ONLY unless rNsimd is put in the lexico index*/
  //Let's make it work on GPU and then make a special accelerator_for that
  //doesn't hide the SIMD direction and keeps explicit in the threadIdx
  //for cross platform
  // FIXME -- can put internal indices into thread loop
  auto buf_p = & buf[0];
  autoView(lat_v, lat, AcceleratorWrite);
  accelerator_forNB(ss, face_ovol/simd[dim],Nsimd,{

    // scalar layout won't coalesce
#ifdef GRID_SIMT
      {
	int blane=acceleratorSIMTlane(Nsimd); // buffer lane
#else
      for(int blane=0;blane<Nsimd;blane++) {
#endif
	int olane=blane%rNsimd;               // reduced lattice lane
	int obit =blane/rNsimd;

	///////////////////////////////////////////////////////////////
	// osite -- potentially one bit from simd in the buffer: (ss<<1)|obit
	///////////////////////////////////////////////////////////////
	int ssp = ss*simd[dim]+obit;
	int b    = ssp%block;
	int n    = ssp/block;
	int osite= b+n*stride + ox*block;
	
	////////////////////////////////////////////
	// isite -- map lane within buffer to lane within lattice
	////////////////////////////////////////////
	Coordinate icoor;
	int lane;
	Lexicographic::CoorFromIndex(icoor,olane,rsimd);
	icoor[dim]=ix;
	Lexicographic::IndexFromCoor(icoor,lane,simd);
	
	///////////////////////////////////////////
	// Transfer into lattice - will coalesce
	///////////////////////////////////////////
	//	sobj obj = extractLane(blane,buf_p[ss+offset]);
	//	insertLane(lane,lat_v[osite],obj);
	const int words=sizeof(vobj)/sizeof(vector_type);
	vector_type * from = (vector_type *)&buf_p[ss+offset];
	vector_type * to   = (vector_type *)&lat_v[osite];
	scalar_type stmp;
	for(int w=0;w<words;w++){
	  stmp = getlane(from[w], blane);
	  putlane(to[w], stmp, lane);
	}
      }
  });
}

template<class vobj> inline void GatherSlice(deviceVector<vobj> &buf,
					     const Lattice<vobj> &lat,
					     int x,
					     int dim,
					     int offset=0)
{
  const int Nsimd=vobj::Nsimd();
  typedef typename vobj::scalar_object sobj;
  typedef typename vobj::scalar_type scalar_type;
  typedef typename vobj::vector_type vector_type;

  autoView(lat_v, lat, AcceleratorRead);

  GridBase *grid = lat.Grid();
  Coordinate simd = grid->_simd_layout;
  int Nd          = grid->Nd();
  int block       = grid->_slice_block[dim];
  int stride      = grid->_slice_stride[dim];
  int nblock      = grid->_slice_nblock[dim];
  int rd          = grid->_rdimensions[dim];

  int ox = x%rd;
  int ix = x/rd;

  int isites = 1; for(int d=0;d<Nd;d++) if( d!=dim) isites*=simd[d];

  Coordinate rsimd= simd;  rsimd[dim]=1; // maybe reduce Nsimd

  int rNsimd = 1; for(int d=0;d<Nd;d++) rNsimd*=rsimd[d];
  
  int face_ovol=block*nblock;

  //  GRID_ASSERT(buf.size()==face_ovol*rNsimd);

  /*This will work GPU ONLY unless rNsimd is put in the lexico index*/
  //Let's make it work on GPU and then make a special accelerator_for that
  //doesn't hide the SIMD direction and keeps explicit in the threadIdx
  //for cross platform
  //For CPU perhaps just run a loop over Nsimd
  auto buf_p = & buf[0];
  accelerator_forNB(ss, face_ovol/simd[dim],Nsimd,{

    // scalar layout won't coalesce
#ifdef GRID_SIMT
      {
	int blane=acceleratorSIMTlane(Nsimd); // buffer lane
#else
      for(int blane=0;blane<Nsimd;blane++) {
#endif
	int olane=blane%rNsimd;               // reduced lattice lane
	int obit =blane/rNsimd;
	
	////////////////////////////////////////////
	// osite
	////////////////////////////////////////////
	int ssp = ss*simd[dim]+obit;
	int b    = ssp%block;
	int n    = ssp/block;
	int osite= b+n*stride + ox*block;

	////////////////////////////////////////////
	// isite -- map lane within buffer to lane within lattice
	////////////////////////////////////////////
	Coordinate icoor;
	int lane;
	Lexicographic::CoorFromIndex(icoor,olane,rsimd);
	icoor[dim]=ix;
	Lexicographic::IndexFromCoor(icoor,lane,simd);
	
	///////////////////////////////////////////
	// Take out of lattice
	///////////////////////////////////////////
	//	sobj obj = extractLane(lane,lat_v[osite]);
	//	insertLane(blane,buf_p[ss+offset],obj);
	const int words=sizeof(vobj)/sizeof(vector_type);
	vector_type * to    = (vector_type *)&buf_p[ss+offset];
	vector_type * from  = (vector_type *)&lat_v[osite];
	scalar_type stmp;
	for(int w=0;w<words;w++){
	  stmp = getlane(from[w], lane);
	  putlane(to[w], stmp, blane);
	}
      }
  });
}


// Face table of PaddedCell::ExchangePeriodicFaces, a kernel argument (so at
// namespace scope: nvcc takes no local type into a device lambda).  Face f is
// one layer of one decomposed dimension; its sites are those of that layer of
// the UNPADDED local volume, lexicographic over the other dimensions, so no
// face contains a corner of the halo.  Unvectorised grids: oSite = sum of
// coordinate times stride.
struct PaddedCellFaceTable {
  enum { MaxFaces = 32 };
  int nfaces, nd;
  int dim[MaxFaces];
  int xs[MaxFaces];              // layer gathered from the input (unpadded coordinate)
  int xt[MaxFaces];              // layer filled in the padded field (padded coordinate)
  uint64_t start[MaxFaces+1];    // first site of face f in the buffers
  int ldim[GRID_MAX_LATTICE_DIMENSION];
  int off [GRID_MAX_LATTICE_DIMENSION];  // interior offset in the padded field
  int istr[GRID_MAX_LATTICE_DIMENSION];  // oSite strides, unpadded
  int ostr[GRID_MAX_LATTICE_DIMENSION];  // oSite strides, padded
};

// State of a split ExchangePeriodicFaces: what ExchangePeriodicFacesComplete
// needs from ExchangePeriodicFacesBegin.
template<class vobj>
struct PaddedCellFacesExchange {
  std::vector<MpiCommsRequest_t> reqs;
  PaddedCellFaceTable F;
  Lattice<vobj> *out  = nullptr;  // the padded field
  vobj *recv          = nullptr;  // device receive buffer
  vobj *hrecv         = nullptr;  // host receive buffer (no device-aware MPI)
  uint64_t nface_sites = 0;
  RealD t_tot = 0;
  bool pending = false;           // Complete still has work to do
};

class PaddedCell {
public:
  GridCartesian * unpadded_grid;
  int dims;
  int depth;
  std::vector<GridCartesian *> grids;

  ~PaddedCell()
  {
    DeleteGrids();
  }
  PaddedCell(int _depth,GridCartesian *_grid)
  {
    unpadded_grid = _grid;
    depth=_depth;
    dims=_grid->Nd();
    AllocateGrids();
    Coordinate local     =unpadded_grid->LocalDimensions();
    Coordinate procs     =unpadded_grid->ProcessorGrid();
    for(int d=0;d<dims;d++){
      if ( procs[d] > 1 ) GRID_ASSERT(local[d]>=depth);
    }
  }
  void DeleteGrids(void)
  {
    Coordinate processors=unpadded_grid->_processors;
    for(int d=0;d<grids.size();d++){
      if ( processors[d] > 1 ) { 
	delete grids[d];
      }
    }
    grids.resize(0);
  };
  void AllocateGrids(void)
  {
    Coordinate local     =unpadded_grid->LocalDimensions();
    Coordinate simd      =unpadded_grid->_simd_layout;
    Coordinate processors=unpadded_grid->_processors;
    Coordinate plocal    =unpadded_grid->LocalDimensions();
    Coordinate global(dims);
    GridCartesian *old_grid = unpadded_grid;
    // expand up one dim at a time
    for(int d=0;d<dims;d++){

      if ( processors[d] > 1 ) { 
	plocal[d] += 2*depth; 
      
	for(int d=0;d<dims;d++){
	  global[d] = plocal[d]*processors[d];
	}

	old_grid = new GridCartesian(global,simd,processors);
      }
      grids.push_back(old_grid);
    }
  };
  template<class vobj>
  inline Lattice<vobj> Extract(const Lattice<vobj> &in) const
  {
    Coordinate processors=unpadded_grid->_processors;

    Lattice<vobj> out(unpadded_grid);

    Coordinate local     =unpadded_grid->LocalDimensions();
    // depends on the MPI spread      
    Coordinate fll(dims,depth);
    Coordinate tll(dims,0); // depends on the MPI spread
    for(int d=0;d<dims;d++){
      if( processors[d]==1 ) fll[d]=0;
    }
    localCopyRegion(in,out,fll,tll,local);
    return out;
  }
  template<class vobj>
  inline Lattice<vobj> Exchange(const Lattice<vobj> &in, const CshiftImplBase<vobj> &cshift = CshiftImplDefault<vobj>()) const
  {
    Coordinate processors=unpadded_grid->_processors;
    int dims = in.Grid()->Nd();
    // An undecomposed dimension is not padded, so Expand on it would only copy
    // its input onto the same grid: those are skipped.  The first decomposed
    // dimension expands from `in` itself, so the chain needs no seed copy.
    int first=-1;
    for(int d=0;d<dims;d++) if ( processors[d] > 1 ) { first=d; break; }
    if ( first < 0 ) return in;  // nothing decomposed: the padded grid IS the input grid
    Lattice<vobj> tmp = Expand(first,in,cshift);
    for(int d=first+1;d<dims;d++){
      if ( processors[d] == 1 ) continue;
      tmp = Expand(d,tmp,cshift); // rvalue && assignment
    }
    return tmp;
  }
  template<class vobj>
  inline Lattice<vobj> ExchangePeriodic(const Lattice<vobj> &in) const
  {
    Coordinate processors=unpadded_grid->_processors;
    int dims = in.Grid()->Nd();
    // As Exchange: undecomposed dimensions are pure copies and are skipped, and
    // the first decomposed dimension expands from `in` so there is no seed copy.
    // On the D+1 mrhs coarse grid (nrhs,1,x,y,z,t) this removes three full
    // coarse-field copies per operator application.
    int first=-1;
    for(int d=0;d<dims;d++) if ( processors[d] > 1 ) { first=d; break; }
    if ( first < 0 ) return in;  // nothing decomposed: the padded grid IS the input grid
    Lattice<vobj> tmp = ExpandPeriodic(first,in);
    for(int d=first+1;d<dims;d++){
      if ( processors[d] == 1 ) continue;
      tmp = ExpandPeriodic(d,tmp); // rvalue && assignment
    }
    return tmp;
  }
  //////////////////////////////////////////////////////////////////////////
  // ExchangePeriodic into fields the caller keeps.  ExchangePeriodic returns
  // a new Lattice per decomposed dimension; called on every coarse operator
  // application that is a device allocation and free per dimension per call,
  // which the allocation cache cannot absorb when many differently sized
  // fields are live (a multigrid's levels).  Here stage holds one field per
  // DECOMPOSED dimension, in order, made once on that dimension's padded grid
  // and reused (an undecomposed dimension is not padded and needs none); the
  // return value is the fully padded one.  Every site of each stage is
  // written on every call (interior by localCopyRegion, faces by
  // ScatterSlice), so no stale data survives from the previous call.  Same
  // result as ExchangePeriodic.
  //////////////////////////////////////////////////////////////////////////
  template<class vobj>
  inline const Lattice<vobj> &ExchangePeriodic(const Lattice<vobj> &in,
					       std::vector<Lattice<vobj> > &stage) const
  {
    Coordinate processors=unpadded_grid->_processors;
    int dims = in.Grid()->Nd();
    int ndec = 0;
    for(int d=0;d<dims;d++) if ( processors[d] > 1 ) ndec++;
    if ( (int)stage.size() != ndec ) {
      stage.clear();
      stage.reserve(ndec);
      for(int d=0;d<dims;d++) if ( processors[d] > 1 ) stage.emplace_back(grids[d]);
    }
    const Lattice<vobj> *cur = &in;
    int s = 0;
    for(int d=0;d<dims;d++){
      if ( processors[d] == 1 ) continue;
      GRID_ASSERT(stage[s].Grid() == grids[d]);
      stage[s].Checkerboard() = cur->Checkerboard();
      Face_exchange(*cur,stage[s],d,depth);
      cur = &stage[s];
      s++;
    }
    return *cur;  // `in` itself when nothing is decomposed
  }
  //////////////////////////////////////////////////////////////////////////
  // Faces-only exchange of every decomposed dimension at once, for a stencil
  // that reads no corner of the halo: one hop, each point displaced along a
  // single axis (NonLocalStencilGeometry::Hops()==1).
  //
  // ExchangePeriodic pads one dimension after another, each from the
  // previous result, so that the later dimensions carry the corners.  That
  // costs, per decomposed dimension, 2*depth gather and 2*depth scatter
  // kernels, an interior copy, three host waits for the device, and an
  // exchange that must complete before the next dimension can start: on a
  // multigrid's coarse levels, where a field is a few thousand sites, these
  // micro-kernels and waits were most of the coarse operator's time.  Here
  // the faces of every dimension are gathered from `in` in one kernel, sent
  // together, and scattered into the fully padded field in one kernel, next
  // to one interior-copy kernel that overlaps the messages: three kernels and
  // one host wait (before the sends) per call.  The padded field is kept by
  // the caller in `stage` (one field on the fully padded grid, made on first
  // use).  Its corners are zeroed when it is made and never written again,
  // since a one-hop stencil never reads them; every other site is rewritten
  // on every call.  At every site such a stencil reads, the result is the
  // same as ExchangePeriodic's.
  //
  // Unvectorised fields only (vobj::Nsimd()==1: the coarse spaces of
  // MultiGeneralCoarsenedOperator); a vectorised field takes the dimension by
  // dimension path.  On return the padded field is complete in the compute
  // stream's order but the host has not waited for it: device work that
  // follows on that stream may read it; the host must accelerator_barrier()
  // first.
  //
  // The exchange can also be split: ExchangePeriodicFacesBegin returns once
  // the messages are posted and the interior copy is queued, and
  // ExchangePeriodicFacesComplete waits for the messages and fills the halo.
  // Device work queued on the compute stream in between may read the
  // interior of the padded field (every site at least depth from a
  // decomposed face), and runs while the messages are in flight.
  //////////////////////////////////////////////////////////////////////////
  template<class vobj>
  inline const Lattice<vobj> &ExchangePeriodicFaces(const Lattice<vobj> &in,
						    std::vector<Lattice<vobj> > &stage) const
  {
    PaddedCellFacesExchange<vobj> x;
    const Lattice<vobj> &out = ExchangePeriodicFacesBegin(in,stage,x);
    ExchangePeriodicFacesComplete(x);
    return out;
  }
  template<class vobj>
  inline const Lattice<vobj> &ExchangePeriodicFacesBegin(const Lattice<vobj> &in,
							 std::vector<Lattice<vobj> > &stage,
							 PaddedCellFacesExchange<vobj> &x) const
  {
    x.pending = false;
    x.reqs.clear();
    if constexpr ( vobj::Nsimd() != 1 ) {
      return ExchangePeriodic(in,stage);
    } else {
      typedef typename vobj::scalar_type scalar_type;
      const int words = sizeof(vobj)/sizeof(scalar_type);

      conformable(in.Grid(),unpadded_grid);
      GridBase *grid = in.Grid();
      Coordinate processors = unpadded_grid->_processors;
      const int nd = grid->Nd();
      int ndec = 0;
      for(int d=0;d<nd;d++) if ( processors[d] > 1 ) ndec++;
      if ( ndec == 0 ) return in;  // nothing decomposed: the padded grid IS the input grid

      GridBase *pgrid = grids.back();  // padded in every decomposed dimension
      if ( stage.size() != 1 || stage[0].Grid() != pgrid ) {
	stage.clear();
	stage.emplace_back(pgrid);
	stage[0] = Zero();             // the corners: never written again
      }
      Lattice<vobj> &out = stage[0];
      out.Checkerboard() = in.Checkerboard();

      ////////////////////////////////////////////////////////////////////////
      // Face table (PaddedCellFaceTable), passed to the kernels by value.
      // Send slots, per decomposed dimension: depth low layers (to
      // coordinate-1), then depth high layers (to coordinate+1).  Receive
      // slot f takes what the neighbour put in its send slot f: the low
      // layers of coordinate+1 fill my high halo, the high layers of
      // coordinate-1 my low halo (the convention of Face_exchange).
      ////////////////////////////////////////////////////////////////////////
      PaddedCellFaceTable F;
      GRID_ASSERT(2*depth*ndec <= (int)PaddedCellFaceTable::MaxFaces);
      GRID_ASSERT(nd <= GRID_MAX_LATTICE_DIMENSION);
      Coordinate ld = grid->_ldimensions;
      F.nd = nd;
      for(int d=0;d<nd;d++){
	F.ldim[d] = ld[d];
	F.off [d] = ( processors[d] > 1 ) ? depth : 0;
	F.istr[d] = grid->_ostride[d];
	F.ostr[d] = pgrid->_ostride[d];
	GRID_ASSERT(pgrid->_ldimensions[d] == ld[d]+2*F.off[d]);
	if ( processors[d] > 1 ) GRID_ASSERT(depth <= ld[d]);
      }
      const uint64_t lsites = grid->lSites();
      int nf = 0;
      F.start[0] = 0;
      for(int d=0;d<nd;d++){
	if ( processors[d] == 1 ) continue;
	for(int dir=0;dir<2;dir++){
	  for(int l=0;l<depth;l++){
	    F.dim[nf] = d;
	    F.xs [nf] = (dir==0) ? l             : ld[d]-depth+l;
	    F.xt [nf] = (dir==0) ? depth+ld[d]+l : l;
	    F.start[nf+1] = F.start[nf] + lsites/ld[d];
	    nf++;
	  }
	}
      }
      F.nfaces = nf;
      const uint64_t nface_sites = F.start[nf];

      // Comms buffers: persistent and grow-only with a large floor, for the
      // reasons given in Face_exchange (registration of small, reallocated
      // device buffers).
      static deviceVector<vobj> send_buf;
      static deviceVector<vobj> recv_buf;
      {
	const size_t floor_elems = (4ull*1024*1024 + sizeof(vobj)-1)/sizeof(vobj);   // >= 4 MB
	size_t need = std::max<size_t>((size_t)nface_sites, floor_elems);
	if ( send_buf.size() < need ) send_buf.resize(need);
	if ( recv_buf.size() < need ) recv_buf.resize(need);
      }
#ifndef ACCELERATOR_AWARE_MPI
      static hostVector<vobj> hsend_buf;
      static hostVector<vobj> hrecv_buf;
      hsend_buf.resize(nface_sites);
      hrecv_buf.resize(nface_sites);
#endif
      x.t_tot = -usecond();

      // (i) every face of every dimension, one kernel; thread = (site,word),
      // word fastest, so neighbouring threads touch neighbouring words.
      {
	autoView(in_v, in, AcceleratorRead);
	scalar_type *sb = (scalar_type *)&send_buf[0];
	accelerator_forNB(idx, nface_sites*words, 1, {
	    uint64_t w = idx % words;
	    uint64_t e = idx / words;
	    int f = 0;
	    while ( e >= F.start[f+1] ) f++;
	    uint64_t i = e - F.start[f];
	    int d = F.dim[f];
	    uint64_t so = 0;
	    for(int k=0;k<F.nd;k++){
	      int c;
	      if ( k == d ) c = F.xs[f];
	      else { c = i % F.ldim[k]; i /= F.ldim[k]; }
	      so += (uint64_t)c*F.istr[k];
	    }
	    sb[e*words+w] = ((const scalar_type *)&in_v[so])[w];
	  });
      }
      accelerator_barrier();  // the sends read the faces

      // (ii) all messages at once
      std::vector<MpiCommsRequest_t> &reqs = x.reqs;
      {
	int f = 0;
	for(int d=0;d<nd;d++){
	  if ( processors[d] == 1 ) continue;
	  int xmit_to_rank, recv_from_rank;   // coordinate-1, coordinate+1
	  grid->ShiftedRanks(d,1,xmit_to_rank,recv_from_rank);
	  for(int dir=0;dir<2;dir++){
	    int dest = (dir==0) ? xmit_to_rank   : recv_from_rank;
	    int from = (dir==0) ? recv_from_rank : xmit_to_rank;
	    for(int l=0;l<depth;l++){
	      int tag = l*1024 + d*2 + dir;
	      uint64_t o = F.start[f];
	      uint64_t bytes = (F.start[f+1]-F.start[f])*sizeof(vobj);
#ifdef ACCELERATOR_AWARE_MPI
	      grid->SendToRecvFromBegin(reqs,(void *)&send_buf[o],dest,(void *)&recv_buf[o],from,bytes,tag);
#else
	      acceleratorCopyFromDevice(&send_buf[o],&hsend_buf[o],bytes);
	      grid->SendToRecvFromBegin(reqs,(void *)&hsend_buf[o],dest,(void *)&hrecv_buf[o],from,bytes,tag);
#endif
	      f++;
	    }
	  }
	}
      }

      // (iii) interior, overlapping the messages
      {
	autoView(in_v , in , AcceleratorRead);
	autoView(out_v, out, AcceleratorWrite);
	accelerator_forNB(idx, lsites*words, 1, {
	    uint64_t w = idx % words;
	    uint64_t i = idx / words;
	    uint64_t so = 0, to = 0;
	    for(int k=0;k<F.nd;k++){
	      int c = i % F.ldim[k]; i /= F.ldim[k];
	      so += (uint64_t)c*F.istr[k];
	      to += (uint64_t)(c+F.off[k])*F.ostr[k];
	    }
	    ((scalar_type *)&out_v[to])[w] = ((const scalar_type *)&in_v[so])[w];
	  });
      }

      x.F           = F;
      x.out         = &out;
      x.recv        = &recv_buf[0];
#ifndef ACCELERATOR_AWARE_MPI
      x.hrecv       = &hrecv_buf[0];
#endif
      x.nface_sites = nface_sites;
      x.pending     = true;
      return out;
    }
  }
  template<class vobj>
  inline void ExchangePeriodicFacesComplete(PaddedCellFacesExchange<vobj> &x) const
  {
    if ( !x.pending ) return;
    x.pending = false;
    if constexpr ( vobj::Nsimd() == 1 ) {
      typedef typename vobj::scalar_type scalar_type;
      const int words = sizeof(vobj)/sizeof(scalar_type);
      GridBase *grid = unpadded_grid;
      const PaddedCellFaceTable F = x.F;
      const uint64_t nface_sites = x.nface_sites;
      const int nf = F.nfaces;
      Lattice<vobj> &out = *x.out;

      RealD t_comms = -usecond();
      grid->CommsComplete(x.reqs);
#ifndef ACCELERATOR_AWARE_MPI
      acceleratorCopyToDevice(x.hrecv,x.recv,nface_sites*sizeof(vobj));
#endif
      t_comms += usecond();

      // (iv) every received face into the halo, one kernel
      {
	autoView(out_v, out, AcceleratorWrite);
	const scalar_type *rb = (const scalar_type *)x.recv;
	accelerator_forNB(idx, nface_sites*words, 1, {
	    uint64_t w = idx % words;
	    uint64_t e = idx / words;
	    int f = 0;
	    while ( e >= F.start[f+1] ) f++;
	    uint64_t i = e - F.start[f];
	    int d = F.dim[f];
	    uint64_t to = 0;
	    for(int k=0;k<F.nd;k++){
	      int c;
	      if ( k == d ) c = F.xt[f];
	      else { c = (i % F.ldim[k]) + F.off[k]; i /= F.ldim[k]; }
	      to += (uint64_t)c*F.ostr[k];
	    }
	    ((scalar_type *)&out_v[to])[w] = rb[e*words+w];
	  });
      }
      acceleratorFenceComputeStream();  // later work on the stream sees the padded field (SYCL)
#ifdef GRID_UVM
      accelerator_barrier();  // the host may touch a unified-memory field directly
#endif
      x.t_tot += usecond();
      if ( GridLogPerformance.isActive() ) {
	std::cout << GridLogPerformance << "PaddedCell::ExchangePeriodicFaces: " << nf
		  << " faces, " << nface_sites*sizeof(vobj)/1.0e6 << " MB, comms "
		  << t_comms/1000 << " ms, total " << x.t_tot/1000 << " ms" << std::endl;
      }
    }
  }
  // expand up one dim at a time
  template<class vobj>
  inline Lattice<vobj> Expand(int dim, const Lattice<vobj> &in, const CshiftImplBase<vobj> &cshift = CshiftImplDefault<vobj>()) const
  {
    Coordinate processors=unpadded_grid->_processors;
    GridBase *old_grid = in.Grid();
    GridCartesian *new_grid = grids[dim];//These are new grids
    Lattice<vobj>  padded(new_grid);
    Lattice<vobj> shifted(old_grid);    
    Coordinate local     =old_grid->LocalDimensions();
    Coordinate plocal    =new_grid->LocalDimensions();
    if(dim==0) conformable(old_grid,unpadded_grid);
    else       conformable(old_grid,grids[dim-1]);

    double tins=0, tshift=0;

    int islocal = 0 ;
    if ( processors[dim] == 1 ) islocal = 1;

    if ( islocal ) {

      // replace with a copy and maybe grid swizzle
      // return in;??
      double t = usecond();
      padded = in;
      tins += usecond() - t;
      
    } else {

      //////////////////////////////////////////////
      // Replace sequence with
      // ---------------------
      // (i) Gather high face(s); start comms
      // (ii) Gather low  face(s); start comms
      // (iii) Copy middle bit with localCopyRegion
      // (iv) Complete high face(s), insert slice(s)
      // (iv) Complete low  face(s), insert slice(s)
      //////////////////////////////////////////////
      // Middle bit
      double t = usecond();
      for(int x=0;x<local[dim];x++){
	InsertSliceLocal(in,padded,x,depth+x,dim);
      }
      tins += usecond() - t;
    
      // High bit
      t = usecond();
      shifted = cshift.Cshift(in,dim,depth);
      tshift += usecond() - t;

      t=usecond();
      for(int x=0;x<depth;x++){
	InsertSliceLocal(shifted,padded,local[dim]-depth+x,depth+local[dim]+x,dim);
      }
      tins += usecond() - t;
    
      // Low bit
      t = usecond();
      shifted = cshift.Cshift(in,dim,-depth);
      tshift += usecond() - t;
    
      t = usecond();
      for(int x=0;x<depth;x++){
	InsertSliceLocal(shifted,padded,x,x,dim);
      }
      tins += usecond() - t;

    }
    std::cout << GridLogPerformance << "PaddedCell::Expand timings: cshift:" << tshift/1000 << "ms, insert-slice:" << tins/1000 << "ms" << std::endl;
    
    return padded;
  }

  template<class vobj>
  inline Lattice<vobj> ExpandPeriodic(int dim, const Lattice<vobj> &in) const
  {
    Coordinate processors=unpadded_grid->_processors;
    GridBase *old_grid = in.Grid();
    GridCartesian *new_grid = grids[dim];//These are new grids
    Lattice<vobj>  padded(new_grid);
    //    Lattice<vobj> shifted(old_grid);    
    Coordinate local     =old_grid->LocalDimensions();
    Coordinate plocal    =new_grid->LocalDimensions();
    if(dim==0) conformable(old_grid,unpadded_grid);
    else       conformable(old_grid,grids[dim-1]);

    //    std::cout << " dim "<<dim<<" local "<<local << " padding to "<<plocal<<std::endl;
    double tins=0, tshift=0;

    int islocal = 0 ;
    if ( processors[dim] == 1 ) islocal = 1;

    if ( islocal ) {
      padded=in; // slightly different interface could avoid a copy operation
    } else {
      Face_exchange(in,padded,dim,depth);
      return padded;
    }
    return padded;
  }
  template<class vobj>
  void Face_exchange(const Lattice<vobj> &from,
		     Lattice<vobj> &to,
		     int dimension,int depth) const
  {
    typedef typename vobj::vector_type vector_type;
    typedef typename vobj::scalar_type scalar_type;
    typedef typename vobj::scalar_object sobj;

    RealD t_gather=0.0;
    RealD t_scatter=0.0;
    RealD t_comms=0.0;
    RealD t_copy=0.0;

    // Packet lifetime: posted to waited. The two directions overlap rather
    // than nest -- bwd is still in flight across the fwd scatter -- so these
    // use the id API and not a scoped range.
    int fwd_trace, bwd_trace;
    
    //    std::cout << GridLogMessage << "dimension " <<dimension<<std::endl;
    //    DumpSliceNorm(std::string("Face_exchange from"),from,dimension);
    GridBase *grid=from.Grid();
    GridBase *new_grid=to.Grid();

    Coordinate lds = from.Grid()->_ldimensions;
    Coordinate nlds=   to.Grid()->_ldimensions;
    Coordinate simd= from.Grid()->_simd_layout;
    int ld    = lds[dimension];
    int nld   = to.Grid()->_ldimensions[dimension];
    const int Nsimd = vobj::Nsimd();

    GRID_ASSERT(depth<=lds[dimension]); // A must be on neighbouring node
    GRID_ASSERT(depth>0);   // A caller bug if zero
    GRID_ASSERT(ld+2*depth==nld);
    ////////////////////////////////////////////////////////////////////////////
    // Face size and byte calculations
    ////////////////////////////////////////////////////////////////////////////
    int buffer_size = 1;
    for(int d=0;d<lds.size();d++){
      if ( d!= dimension) buffer_size=buffer_size*lds[d];
    }
    buffer_size = buffer_size  / Nsimd;
    int rNsimd = Nsimd / simd[dimension];
    GRID_ASSERT( buffer_size == from.Grid()->_slice_nblock[dimension]*from.Grid()->_slice_block[dimension] / simd[dimension]);

    // Comms buffers: persistent, grow-only, with a large floor.  2026-08-29: with the
    // libfabric registration cache disabled (FI_MR_CACHE_MAX_COUNT=0) every rank
    // failed NO_TRANSLATION on the FIRST coarse-coarse exchange (7.7 KB faces from
    // small, per-call-resized deviceVectors) while the fine stencil (shm window) and
    // the larger L1 faces (~120 KB) registered fine.  Small hipMallocs are runtime
    // sub-allocations; separate registrations of two of them from one pool are what
    // a cache masks and churn later exposes (the intermittent NO_TRANSLATION/hang at
    // NRHS>=12).  A large, never-reallocated buffer removes both the sub-allocation
    // and the per-call realloc churn.  Hypothesis under test; the A/B is the same
    // job with and without the cache.
    static deviceVector<vobj> send_buf; 
    static deviceVector<vobj> recv_buf;
    {
      const size_t floor_elems = (4ull*1024*1024 + sizeof(vobj)-1)/sizeof(vobj);   // >= 4 MB
      size_t need = std::max<size_t>((size_t)buffer_size*2*depth, floor_elems);
      if ( send_buf.size() < need ) send_buf.resize(need);
      if ( recv_buf.size() < need ) recv_buf.resize(need);
    }
#ifndef ACCELERATOR_AWARE_MPI
    static hostVector<vobj> hsend_buf; 
    static hostVector<vobj> hrecv_buf;
    hsend_buf.resize(buffer_size*2*depth);    
    hrecv_buf.resize(buffer_size*2*depth);
#endif    

    std::vector<MpiCommsRequest_t> fwd_req;   
    std::vector<MpiCommsRequest_t> bwd_req;   

    int words = buffer_size;
    int bytes = words * sizeof(vobj);

    ////////////////////////////////////////////////////////////////////////////
    // Communication coords
    ////////////////////////////////////////////////////////////////////////////
    int comm_proc = 1;
    int xmit_to_rank;
    int recv_from_rank;
    grid->ShiftedRanks(dimension,comm_proc,xmit_to_rank,recv_from_rank);

    ////////////////////////////////////////////////////////////////////////////
    // Gather all surface terms up to depth "d"
    ////////////////////////////////////////////////////////////////////////////
    RealD t;
    RealD t_tot=-usecond();
    int plane=0;
    for ( int d=0;d < depth ; d ++ ) {
      t=usecond();
      GatherSlice(send_buf,from,d,dimension,plane*buffer_size); plane++;
      t_gather+=usecond()-t;
    }
    for ( int d=0;d < depth ; d ++ ) {
      t=usecond();
      GatherSlice(send_buf,from,ld-depth+d,dimension,plane*buffer_size); plane++;
      t_gather+= usecond() - t;
    }
    accelerator_barrier();
    for ( int d=0;d < depth ; d ++ ) {
      int tag = d*1024 + dimension*2+0;
      t=usecond();

      if(d==0) fwd_trace = traceStart("PaddedCellFwdMPI");
#ifdef ACCELERATOR_AWARE_MPI
      grid->SendToRecvFromBegin(fwd_req,
				(void *)&send_buf[d*buffer_size], xmit_to_rank,
				(void *)&recv_buf[d*buffer_size], recv_from_rank, bytes, tag);
#else
      acceleratorCopyFromDevice(&send_buf[d*buffer_size],&hsend_buf[d*buffer_size],bytes);
      grid->SendToRecvFromBegin(fwd_req,
				(void *)&hsend_buf[d*buffer_size], xmit_to_rank,
				(void *)&hrecv_buf[d*buffer_size], recv_from_rank, bytes, tag);
#endif
      t_comms+=usecond()-t;
    }
    for ( int d=0;d < depth ; d ++ ) {
      int tag = d*1024 + dimension*2+1;
      t=usecond();
      if (d==0) bwd_trace = traceStart("PaddedCellBwdMPI");
#ifdef ACCELERATOR_AWARE_MPI
      grid->SendToRecvFromBegin(bwd_req,
				(void *)&send_buf[(d+depth)*buffer_size], recv_from_rank,
				(void *)&recv_buf[(d+depth)*buffer_size], xmit_to_rank, bytes,tag);
#else
      acceleratorCopyFromDevice(&send_buf[(d+depth)*buffer_size],&hsend_buf[(d+depth)*buffer_size],bytes);
      grid->SendToRecvFromBegin(bwd_req,
				(void *)&hsend_buf[(d+depth)*buffer_size], recv_from_rank,
				(void *)&hrecv_buf[(d+depth)*buffer_size], xmit_to_rank, bytes,tag);
#endif      
      t_comms+=usecond()-t;
    }

    ////////////////////////////////////////////////////////////////////////////
    // Copy interior -- overlap this with comms
    ////////////////////////////////////////////////////////////////////////////
    int Nd = new_grid->Nd();
    Coordinate LL(Nd,0);
    Coordinate sz = grid->_ldimensions;
    Coordinate toLL(Nd,0);
    toLL[dimension]=depth;
    t=usecond();
    localCopyRegion(from,to,LL,toLL,sz);
    t_copy= usecond() - t;
    
    ////////////////////////////////////////////////////////////////////////////
    // Scatter all faces
    ////////////////////////////////////////////////////////////////////////////
    plane=0;

    t=usecond();
    grid->CommsComplete(fwd_req);
    traceStop(fwd_trace);
#ifndef ACCELERATOR_AWARE_MPI
    for ( int d=0;d < depth ; d ++ ) {
      acceleratorCopyToDevice(&hrecv_buf[d*buffer_size],&recv_buf[d*buffer_size],bytes);
    }
#endif
    t_comms+= usecond() - t;
    
    t=usecond();
    for ( int d=0;d < depth ; d ++ ) {
      ScatterSlice(recv_buf,to,nld-depth+d,dimension,plane*buffer_size); plane++;
    }
    t_scatter= usecond() - t;

    t=usecond();
    grid->CommsComplete(bwd_req);
    traceStop(bwd_trace);
#ifndef ACCELERATOR_AWARE_MPI
    for ( int d=0;d < depth ; d ++ ) {
      acceleratorCopyToDevice(&hrecv_buf[(d+depth)*buffer_size],&recv_buf[(d+depth)*buffer_size],bytes);
    }
#endif
    t_comms+= usecond() - t;
    
    t=usecond();
    for ( int d=0;d < depth ; d ++ ) {
      ScatterSlice(recv_buf,to,d,dimension,plane*buffer_size); plane++;
    }
    accelerator_barrier();
    t_scatter+= usecond() - t;
    t_tot+=usecond();


    std::cout << GridLogPerformance << "PaddedCell::Expand new timings: gather :" << t_gather/1000  << "ms"<<std::endl;
    std::cout << GridLogPerformance << "PaddedCell::Expand new timings: scatter:" << t_scatter/1000   << "ms"<<std::endl;
    std::cout << GridLogPerformance << "PaddedCell::Expand new timings: copy   :" << t_copy/1000      << "ms"<<std::endl;
    std::cout << GridLogPerformance << "PaddedCell::Expand new timings: comms  :" << t_comms/1000     << "ms"<<std::endl;
    std::cout << GridLogPerformance << "PaddedCell::Expand new timings: total  :" << t_tot/1000     << "ms"<<std::endl;
    std::cout << GridLogPerformance << "PaddedCell::Expand new timings: gather :" << depth*4.0*bytes/t_gather << "MB/s"<<std::endl;
    std::cout << GridLogPerformance << "PaddedCell::Expand new timings: scatter:" << depth*4.0*bytes/t_scatter<< "MB/s"<<std::endl;
    std::cout << GridLogPerformance << "PaddedCell::Expand new timings: comms  :" << (RealD)4.0*bytes/t_comms   << "MB/s"<<std::endl;
    std::cout << GridLogPerformance << "PaddedCell::Expand new timings: face bytes  :" << depth*bytes/1e6 << "MB"<<std::endl;
  }
  
};
 

NAMESPACE_END(Grid);



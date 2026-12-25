/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./Grid/algorithms/multigrid/EvenOddCoarseOperator.h

    Copyright (C) 2026

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.

    See the full license in the file "LICENSE" in the top level distribution
    directory
*************************************************************************************/
/*  END LEGAL */
#pragma once

#include <Grid/algorithms/multigrid/GeneralCoarsenedMatrixMultiRHS.h>

NAMESPACE_BEGIN(Grid);

//////////////////////////////////////////////////////////////////////
// Even-odd preconditioned solves with a coarse operator.
//
// A nearest-neighbour (one hop) coarse operator couples a site to itself and
// to sites of the other parity only:
//
//        | X_ee  H_eo |
//    A = |            |     X: site-diagonal blocks (shift included)
//        | H_oe  X_oo |     H: the 2D hops
//
// so one parity can be eliminated exactly.  With G = H X^-1 (the hop out of a
// site, after the inverse of that site's diagonal block) the system solved is,
// on the even sites,
//
//    S y = b_e - G_eo b_o,      S = 1 - G_eo G_oe,
//    x_e = X_ee^-1 y,           x_o = X_oo^-1 (b_o - G_oe y).
//
// The residual b - A x of the full system equals the residual of the even one
// on the even sites and is zero on the odd ones, so the residual a Krylov
// solver of S monitors is the full one.
//
//   EvenOddCoarseOperator   S, with Prepare (the right hand side), Residual
//                           and Reconstruct (x from y)
//   EvenOddCoarseCycle      a two-level cycle that preconditions S, the
//                           counterpart of MrhsCoarseThreeLevelPrec
//   EvenOddCoarseSolve      Prepare, a solver of S, Reconstruct: A x = b
//
// G is folded once per Import.  An application of S is two hops, each over
// half the sites and 2D legs: it reads 4D blocks per even site, where an
// application of A reads 2D+1 on each of twice as many sites, and exchanges
// the halo twice, one parity's sites at a time.  The blocks are kept in 16-bit
// fixed point with one float scale per block, so S and A differ by the
// rounding (1/65534 of a block's largest element): meant for a preconditioner.
//
// The hop kernel reads a remote neighbour from the receive buffer, so there is
// no padded copy of the field: a hop is a gather of the faces, the messages
// and one kernel.
//
// Fields of the even system live on the full coarse grid and are zero on the
// odd sites: the red-black grid needs an even number of sites per rank in
// every vectorised direction, which coarse grids often do not have, and on a
// coarse level the linear algebra on the zeros costs little next to a kernel
// launch.  One right hand side, unvectorised single precision coarse spaces,
// and even global extents in every direction (else the periodic lattice has no
// two parities).
//////////////////////////////////////////////////////////////////////

// Exchange buffers, shared by every even-odd coarse operator of the process:
// large and never freed, so that rebuilding a multigrid hands no new device
// memory to the MPI library (see PaddedCell::Face_exchange).
struct EvenOddCoarseBuffers {
  deviceVector<ComplexF> send, recv;
#ifndef ACCELERATOR_AWARE_MPI
  hostVector<ComplexF> hsend, hrecv;
#endif
  static EvenOddCoarseBuffers &Get(uint64_t need)
  {
    static EvenOddCoarseBuffers b;
    const uint64_t size = std::max<uint64_t>(need,4ull*1024*1024/sizeof(ComplexF));
    if ( b.send.size() < size ) b.send.resize(size);
    if ( b.recv.size() < size ) b.recv.resize(size);
#ifndef ACCELERATOR_AWARE_MPI
    if ( b.hsend.size() < size ) b.hsend.resize(size);
    if ( b.hrecv.size() < size ) b.hrecv.resize(size);
#endif
    return b;
  }
};

template<class CoarseOp,int nbasis>
class EvenOddCoarseOperator : public LinearOperatorBase<typename CoarseOp::CoarseVector> {
public:
  typedef typename CoarseOp::CoarseVector Field;
  typedef typename CoarseOp::CoarseMatrix Matrix;
  struct alignas(4) HalfComplex { int16_t re, im; };

  // What a hop writes on the sites it does not update
  enum OtherParity { OtherUntouched = 0, OtherZero = 1, OtherCopy = 2 };

  static constexpr uint64_t block = (uint64_t)nbasis*nbasis;

  GridCartesian *coarse;            // D dimensional
  uint64_t  sites;
  long long *count;                 // tally of applications (may be null)

  // Sites ordered by parity: position b holds site order[b]; parity P has
  // positions first[P] .. first[P]+number[P]-1.
  uint64_t first[2], number[2];
  deviceVector<int32_t> order;

  // Legs: the stencil points that hop.  nbr[l*sites+b]: the neighbour position
  // b reads on leg l, a local site if >= 0, else element -1-nbr of the receive
  // buffer.
  int legs = 0, self = -1;
  std::vector<int> leg_point;
  deviceVector<int32_t> nbr;

  // Halo: face f is one layer of a decomposed dimension; it takes
  // face_slots[f] buffer elements from face_first[f] on, enough for either
  // parity.  gather[q]: the sites of parity q the buffer takes.
  struct Face { int dim, dir; };
  std::vector<Face>     faces;
  std::vector<uint64_t> face_first, face_slots;
  uint64_t buffer_sites = 0;
  deviceVector<int32_t> gather[2];

  deviceVector<HalfComplex> G;      // [position][leg], blocks column major
  deviceVector<float>       Gscale; // [position][leg]
  deviceVector<ComplexF>    X, Xinv;// [site], blocks column major

  Field t, w;

  static bool Supports(GridCartesian *grid)
  {
    const Coordinate g = grid->GlobalDimensions();
    for(int d=0;d<(int)g.size();d++) if ( g[d]%2 ) return false;
    return true;
  }

  // _coarse: the D dimensional, unvectorised grid of the coarse operator.
  // one:     the D+1 dimensional grid with one right hand side the fields use.
  EvenOddCoarseOperator(GridCartesian *_coarse,GridBase *one,long long *_count)
    : coarse(_coarse), sites(_coarse->lSites()), count(_count), t(one), w(one)
  {
    GRID_ASSERT(Supports(coarse));
    GRID_ASSERT(coarse->oSites() == coarse->lSites());
    GRID_ASSERT(one->oSites()    == coarse->lSites());
    GRID_ASSERT(sizeof(typename Field::vector_object)  == nbasis*sizeof(ComplexF));
    GRID_ASSERT(sizeof(typename Matrix::vector_object) == block*sizeof(ComplexF));
  }

  template<class T> static void Upload(const std::vector<T> &host,deviceVector<T> &dev)
  {
    dev.resize(host.size());
    if ( host.size() ) acceleratorCopyToDevice((void *)&host[0],(void *)&dev[0],host.size()*sizeof(T));
  }

  ////////////////////////////////////////////////////////////////////
  // Site order, faces and neighbours, from the operator's own stencil.
  // padded_nbr[l*sites+b]: the neighbour's site in the padded volume.
  ////////////////////////////////////////////////////////////////////
  void Tables(CoarseOp &A,std::vector<int32_t> &padded_nbr)
  {
    NonLocalStencilGeometry &geom = A.Geometry();
    GRID_ASSERT(geom.Hops() == 1);          // a second hop couples equal parities
    const int nd = coarse->_ndimension;
    const int np = geom.npoint;
    leg_point.clear();
    self = -1;
    for(int p=0;p<np;p++){
      bool zero = true;
      for(int d=0;d<(int)geom.shifts[p].size();d++) zero = zero && (geom.shifts[p][d]==0);
      if ( zero ) self = p;
      else        leg_point.push_back(p);
    }
    GRID_ASSERT(self >= 0);
    legs = leg_point.size();

    const Coordinate local = coarse->LocalDimensions();
    const Coordinate procs = coarse->_processors;
    int offset = 0;                         // parity of this rank's first site
    for(int d=0;d<nd;d++) offset += coarse->_processor_coor[d]*local[d];

    std::vector<int32_t> list[2];
    for(uint64_t ss=0;ss<sites;ss++){
      Coordinate x;
      Lexicographic::CoorFromIndex(x,(int)ss,local);
      int sum = offset;
      for(int d=0;d<nd;d++) sum += x[d];
      list[sum%2].push_back((int32_t)ss);
    }
    std::vector<int32_t> horder(list[0]);
    horder.insert(horder.end(),list[1].begin(),list[1].end());
    first[0]  = 0;              number[0] = list[0].size();
    first[1]  = list[0].size(); number[1] = list[1].size();
    Upload(horder,order);

    ////////////////////////////////////////////////////////////////////
    // Faces.  dir 0: the low layer, sent to coordinate-1, filling its high
    // halo; dir 1: the high layer, sent to coordinate+1.  Sender and receiver
    // number a face's sites of one parity in the same order, lexicographic
    // over the other dimensions.
    ////////////////////////////////////////////////////////////////////
    faces.clear(); face_first.clear(); face_slots.clear();
    buffer_sites = 0;
    for(int d=0;d<nd;d++){
      if ( procs[d] == 1 ) continue;
      for(int dir=0;dir<2;dir++){
	const uint64_t slots = (sites/local[d]+1)/2;
	faces.push_back({d,dir});
	face_first.push_back(buffer_sites);
	face_slots.push_back(slots);
	buffer_sites += slots;
      }
    }
    std::vector<int32_t> hgather[2];
    // slot[f][i]: buffer element of the i-th site of the halo layer face f fills
    std::vector<std::vector<int32_t> > slot(faces.size());
    for(int q=0;q<2;q++) hgather[q].assign(buffer_sites,0);   // unused elements send site 0
    for(int f=0;f<(int)faces.size();f++){
      const int d = faces[f].dim, dir = faces[f].dir;
      Coordinate face = local; face[d] = 1;
      const uint64_t nface = sites/local[d];
      slot[f].resize(nface);
      uint64_t sent[2] = {0,0}, received[2] = {0,0};
      for(uint64_t i=0;i<nface;i++){
	Coordinate x;
	Lexicographic::CoorFromIndex(x,(int)i,face);
	int sum = offset;
	for(int e=0;e<nd;e++) if ( e!=d ) sum += x[e];
	// the site sent
	x[d] = (dir==0) ? 0 : local[d]-1;
	int32_t ss;
	Lexicographic::IndexFromCoor(x,ss,local);
	const int qs = (sum+x[d])%2;
	hgather[qs][face_first[f]+sent[qs]++] = ss;
	// the site received: coordinate local[d] (dir 0) or -1 (dir 1) of this rank
	const int qr = (sum + ((dir==0) ? local[d] : 1))%2;
	slot[f][i] = (int32_t)(face_first[f]+received[qr]++);
      }
      for(int q=0;q<2;q++) GRID_ASSERT(sent[q]<=face_slots[f] && received[q]<=face_slots[f]);
    }
    for(int q=0;q<2;q++) Upload(hgather[q],gather[q]);

    ////////////////////////////////////////////////////////////////////
    // Neighbours, read off the operator's stencil on the padded volume.
    ////////////////////////////////////////////////////////////////////
    std::vector<GeneralStencilEntry> entries(A.Stencil._entries.size());
    acceleratorCopyFromDevice((void *)&A.Stencil._entries[0],(void *)&entries[0],
			      entries.size()*sizeof(GeneralStencilEntry));
    const Coordinate padded = A.CellD.grids.back()->LocalDimensions();
    Coordinate margin(nd);
    for(int d=0;d<nd;d++) margin[d] = (padded[d]-local[d])/2;
    std::vector<int32_t> hnbr((uint64_t)legs*sites);
    padded_nbr.resize((uint64_t)legs*sites);
    for(uint64_t b=0;b<sites;b++){
      Coordinate x, y;
      Lexicographic::CoorFromIndex(x,horder[b],local);
      for(int d=0;d<nd;d++) x[d] += margin[d];
      int32_t ps;
      Lexicographic::IndexFromCoor(x,ps,padded);
      for(int l=0;l<legs;l++){
	const int32_t pn = (int32_t)entries[(uint64_t)ps*np+leg_point[l]]._offset;
	padded_nbr[l*sites+b] = pn;
	Lexicographic::CoorFromIndex(y,pn,padded);
	int out = -1, dir = 0;
	for(int d=0;d<nd;d++){
	  y[d] -= margin[d];
	  if ( y[d] < 0 || y[d] >= local[d] ) {
	    GRID_ASSERT(out == -1);         // one hop leaves in one dimension
	    out = d;
	    dir = (y[d] < 0) ? 1 : 0;
	  }
	}
	int32_t n;
	if ( out < 0 ) {
	  Lexicographic::IndexFromCoor(y,n,local);
	} else {
	  int f = 0;
	  while ( faces[f].dim != out || faces[f].dir != dir ) f++;
	  Coordinate face = local; face[out] = 1;
	  y[out] = 0;
	  int32_t i;
	  Lexicographic::IndexFromCoor(y,i,face);
	  n = -1-slot[f][i];
	}
	hnbr[l*sites+b] = n;
      }
    }
    Upload(hnbr,nbr);
  }

  ////////////////////////////////////////////////////////////////////
  // Take A + shift: its diagonal blocks, their inverses, and G.  To be called
  // again whenever A changes.  Reads A's matrix point by point; A is not
  // referenced afterwards.
  ////////////////////////////////////////////////////////////////////
  void Import(CoarseOp &A,RealD shift)
  {
    std::vector<int32_t> hpadded;
    Tables(A,hpadded);
    deviceVector<int32_t> padded_nbr;
    Upload(hpadded,padded_nbr);

    // Diagonal blocks.  Column major, as the coarse operator's: element (row
    // i, column j) at [j*nbasis+i].
    Matrix M(coarse);
    A.ExtractMatrix(self,M);
    std::vector<ComplexF> hX(sites*block), hXinv(sites*block);
    {
      autoView(M_v,M,CpuRead);
      const ComplexF *m = (const ComplexF *)&M_v[0];
      thread_for(ss,sites,{
	  typedef Eigen::Matrix<std::complex<double>,Eigen::Dynamic,Eigen::Dynamic> Block;
	  Block D(nbasis,nbasis);
	  for(int j=0;j<nbasis;j++)
	    for(int i=0;i<nbasis;i++){
	      const ComplexF z = m[ss*block+j*nbasis+i];
	      D(i,j) = std::complex<double>(z.real()+(i==j ? shift : 0.0),z.imag());
	    }
	  const Block Dinv = D.partialPivLu().inverse();
	  for(int j=0;j<nbasis;j++)
	    for(int i=0;i<nbasis;i++){
	      hX   [ss*block+j*nbasis+i] = ComplexF(D(i,j).real(),D(i,j).imag());
	      hXinv[ss*block+j*nbasis+i] = ComplexF(Dinv(i,j).real(),Dinv(i,j).imag());
	    }
	});
    }
    Upload(hX,X);
    Upload(hXinv,Xinv);

    // The inverses on the padded volume: G needs the neighbour's.
    {
      autoView(M_v,M,CpuWrite);
      ComplexF *m = (ComplexF *)&M_v[0];
      thread_for(e,sites*block,{ m[e] = hXinv[e]; });
    }
    const Matrix P = A.CellD.ExchangePeriodic(M);

    G.resize(sites*legs*block);
    Gscale.resize(sites*legs);
    deviceVector<ComplexF> product(sites*block);
    for(int l=0;l<legs;l++){
      A.ExtractMatrix(leg_point[l],M);
      Fold(l,M,P,&padded_nbr[l*sites],&product[0]);
    }
  }

  // G on one leg: H X^-1 into product, then to 16-bit storage
  void Fold(int l,const Matrix &H,const Matrix &P,const int32_t *pnbr,ComplexF *product)
  {
    const uint64_t nel = block;
    const uint64_t nl  = legs;
    const int32_t *ord = &order[0];
    {
      autoView(H_v,H,AcceleratorRead);
      autoView(P_v,P,AcceleratorRead);
      const ComplexF *h = (const ComplexF *)&H_v[0];
      const ComplexF *p = (const ComplexF *)&P_v[0];
      accelerator_for(idx,sites*nel,1,{
	  const uint64_t b = idx/nel;
	  const uint64_t e = idx%nel;
	  const uint64_t j = e/nbasis;
	  const uint64_t i = e%nbasis;
	  const ComplexF *hb = h + (uint64_t)ord[b]*nel + i;
	  const ComplexF *pb = p + (uint64_t)pnbr[b]*nel + j*nbasis;
	  float re = 0.0f, im = 0.0f;
	  for(int k=0;k<nbasis;k++){
	    const ComplexF a = hb[k*nbasis];
	    const ComplexF c = pb[k];
	    re += a.real()*c.real() - a.imag()*c.imag();
	    im += a.real()*c.imag() + a.imag()*c.real();
	  }
	  product[idx] = ComplexF(re,im);
	});
    }
    HalfComplex *g = &G[0];
    float       *s = &Gscale[0];
    accelerator_for(b,sites,1,{
	const ComplexF *a = product + b*nel;
	float m = 0.0f;
	for(uint64_t e=0;e<nel;e++){
	  const float x = fabsf(a[e].real());
	  const float y = fabsf(a[e].imag());
	  m = (x > m) ? x : m;
	  m = (y > m) ? y : m;
	}
	const float scale = (m > 0.0f) ? m/32767.0f : 1.0f;
	const float inv   = 1.0f/scale;
	const uint64_t blk = b*nl+l;
	s[blk] = scale;
	for(uint64_t e=0;e<nel;e++){
	  float x = rintf(a[e].real()*inv);
	  float y = rintf(a[e].imag()*inv);
	  x = (x > 32767.0f) ? 32767.0f : ((x < -32767.0f) ? -32767.0f : x);
	  y = (y > 32767.0f) ? 32767.0f : ((y < -32767.0f) ? -32767.0f : y);
	  g[blk*nel+e].re = (int16_t)x;
	  g[blk*nel+e].im = (int16_t)y;
	}
      });
  }

  ////////////////////////////////////////////////////////////////////
  // The faces' sites of parity q of in, into the receive buffers of the
  // neighbours.  Work queued earlier on the device is complete on return.
  ////////////////////////////////////////////////////////////////////
  void Exchange(const Field &in,int q)
  {
    if ( buffer_sites == 0 ) return;
    GRID_TRACE("EvenOddCoarseExchange");
    EvenOddCoarseBuffers &buf = EvenOddCoarseBuffers::Get(buffer_sites*nbasis);
    {
      const int32_t *site = &gather[q][0];
      ComplexF *sb = &buf.send[0];
      autoView(in_v,in,AcceleratorRead);
      const ComplexF *x = (const ComplexF *)&in_v[0];
      accelerator_forNB(idx,buffer_sites*nbasis,1,{
	  sb[idx] = x[(uint64_t)site[idx/nbasis]*nbasis + idx%nbasis];
	});
    }
    accelerator_barrier();                  // the sends read the faces
    std::vector<MpiCommsRequest_t> reqs;
    for(int f=0;f<(int)faces.size();f++){
      int low, high;                        // ranks at coordinate-1, coordinate+1
      coarse->ShiftedRanks(faces[f].dim,1,low,high);
      const int dest = (faces[f].dir==0) ? low  : high;
      const int from = (faces[f].dir==0) ? high : low;
      const uint64_t o     = face_first[f]*nbasis;
      const uint64_t bytes = face_slots[f]*nbasis*sizeof(ComplexF);
#ifdef ACCELERATOR_AWARE_MPI
      coarse->SendToRecvFromBegin(reqs,(void *)&buf.send[o],dest,(void *)&buf.recv[o],from,bytes,f);
#else
      acceleratorCopyFromDevice((void *)&buf.send[o],(void *)&buf.hsend[o],bytes);
      coarse->SendToRecvFromBegin(reqs,(void *)&buf.hsend[o],dest,(void *)&buf.hrecv[o],from,bytes,f);
#endif
    }
    coarse->CommsComplete(reqs);
#ifndef ACCELERATOR_AWARE_MPI
    acceleratorCopyToDevice((void *)&buf.hrecv[0],(void *)&buf.recv[0],buffer_sites*nbasis*sizeof(ComplexF));
#endif
  }

  // Rows one thread computes: its lane on a GPU, all on a CPU.
  static accelerator_inline void Rows(int &r0,int &r1)
  {
#ifdef GRID_SIMT
    r0 = acceleratorSIMTlane(nbasis);
    r1 = r0+1;
#else
    r0 = 0;
    r1 = nbasis;
#endif
  }

  ////////////////////////////////////////////////////////////////////
  // On the sites of parity P:  out = cu u + cv v + g G in, reading in on the
  // other parity only.  A field whose coefficient is zero is not read.  The
  // sites of the other parity of out as told by other (OtherCopy: from in).
  // Queued: the caller waits for the device.
  ////////////////////////////////////////////////////////////////////
  void Hop(int P,float cu,const Field &u,float cv,const Field &v,float g,const Field &in,
	   Field &out,int other)
  {
    Exchange(in,1-P);
    GRID_TRACE("EvenOddCoarseHop");
    const uint64_t ns   = sites;
    const uint64_t nP   = number[P];
    const uint64_t ntot = (other==OtherUntouched) ? nP : nP+number[1-P];
    const uint64_t bP   = first[P];
    const uint64_t bQ   = first[1-P];
    const int      nl   = legs;
    const int32_t     *ord = &order[0];
    const int32_t     *nb  = &nbr[0];
    const HalfComplex *gm  = &G[0];
    const float       *gs  = &Gscale[0];
    const ComplexF    *rb  = buffer_sites ? &EvenOddCoarseBuffers::Get(buffer_sites*nbasis).recv[0] : nullptr;
    autoView(u_v  ,u  ,AcceleratorRead);
    autoView(v_v  ,v  ,AcceleratorRead);
    autoView(in_v ,in ,AcceleratorRead);
    autoView(out_v,out,AcceleratorWrite);
    const ComplexF *up = (const ComplexF *)&u_v[0];
    const ComplexF *vp = (const ComplexF *)&v_v[0];
    const ComplexF *x  = (const ComplexF *)&in_v[0];
    ComplexF       *y  = (ComplexF *)&out_v[0];
    // Thread (site, row): the threads of a site read one column of a block
    // together, so the matrix reads coalesce, and share the neighbour's
    // element, which is broadcast.
    accelerator_forNB(j,ntot,nbasis,{
	int r0, r1;
	Rows(r0,r1);
	if ( j < nP ) {
	  const uint64_t b  = bP+j;
	  const uint64_t ss = ord[b];
	  for(int r=r0;r<r1;r++){
	    float ar = 0.0f, ai = 0.0f;
	    for(int l=0;l<nl;l++){
	      const uint64_t blk    = b*nl+l;
	      const HalfComplex *h  = gm + blk*nbasis*nbasis + r;   // column c at h[c*nbasis]
	      const int32_t n       = nb[l*ns+b];
	      const ComplexF *xv    = (n >= 0) ? x + (uint64_t)n*nbasis : rb + (uint64_t)(-1-n)*nbasis;
	      float br = 0.0f, bi = 0.0f;
	      for(int c=0;c<nbasis;c++){
		const HalfComplex q = h[c*nbasis];
		const ComplexF   xc = xv[c];
		const float qr = q.re, qi = q.im;
		const float xr = xc.real(), xi = xc.imag();
		br += qr*xr - qi*xi;
		bi += qr*xi + qi*xr;
	      }
	      const float s = gs[blk];
	      ar += s*br;
	      ai += s*bi;
	    }
	    ar *= g;
	    ai *= g;
	    if ( cu != 0.0f ) { const ComplexF z = up[ss*nbasis+r]; ar += cu*z.real(); ai += cu*z.imag(); }
	    if ( cv != 0.0f ) { const ComplexF z = vp[ss*nbasis+r]; ar += cv*z.real(); ai += cv*z.imag(); }
	    y[ss*nbasis+r] = ComplexF(ar,ai);
	  }
	} else {
	  const uint64_t ss = ord[bQ+(j-nP)];
	  for(int r=r0;r<r1;r++){
	    if ( other == OtherCopy ) y[ss*nbasis+r] = x[ss*nbasis+r];
	    else                      y[ss*nbasis+r] = ComplexF(0.0f,0.0f);
	  }
	}
      });
  }

  // out = S in on the even sites, zero on the odd ones
  void Op(const Field &in,Field &out) override
  {
    if ( count ) ++*count;
    Hop(Odd ,0.0f,in,0.0f,in, 1.0f,in,t  ,OtherUntouched);
    Hop(Even,1.0f,in,0.0f,in,-1.0f,t ,out,OtherZero);
    accelerator_barrier();
  }
  // r = b - S y on the even sites, zero on the odd ones
  void Residual(const Field &b,const Field &y,Field &r)
  {
    if ( count ) ++*count;
    Hop(Odd ,0.0f,y,0.0f, y, 1.0f,y,t,OtherUntouched);
    Hop(Even,1.0f,b,-1.0f,y, 1.0f,t,r,OtherZero);
    accelerator_barrier();
  }
  // The even system's right hand side.  Prepare and Reconstruct are one hop
  // each: one application of S in the tally, together.
  void Prepare(const Field &b,Field &be)
  {
    Hop(Even,1.0f,b,0.0f,b,-1.0f,b,be,OtherZero);
    accelerator_barrier();
  }
  // The solution x of the full system from y
  void Reconstruct(const Field &b,const Field &y,Field &x)
  {
    if ( count ) ++*count;
    Hop(Odd,1.0f,b,0.0f,b,-1.0f,y,w,OtherCopy);
    const uint64_t n = sites*nbasis;
    const ComplexF *m = &Xinv[0];
    autoView(w_v,w,AcceleratorRead);
    autoView(x_v,x,AcceleratorWrite);
    const ComplexF *in = (const ComplexF *)&w_v[0];
    ComplexF *o = (ComplexF *)&x_v[0];
    accelerator_for(idx,n,1,{
	const uint64_t ss = idx/nbasis;
	const uint64_t i  = idx%nbasis;
	const ComplexF *row = m + ss*nbasis*nbasis + i;
	const ComplexF *v   = in + ss*nbasis;
	ComplexF sum(0.0f,0.0f);
	for(int j=0;j<nbasis;j++) sum = sum + row[j*nbasis]*v[j];
	o[idx] = sum;
      });
  }
  // out = a + X_ee e on the even sites, zero on the odd ones: a correction e to
  // x_e, added to an iterate of the even system
  void AddDiagonal(const Field &a,const Field &e,Field &out)
  {
    const uint64_t nE = number[Even];
    const uint64_t b0 = first[Even];
    const uint64_t b1 = first[Odd];
    const ComplexF *m = &X[0];
    const int32_t *ord = &order[0];
    autoView(a_v,a,AcceleratorRead);
    autoView(e_v,e,AcceleratorRead);
    autoView(out_v,out,AcceleratorWrite);
    const ComplexF *ap = (const ComplexF *)&a_v[0];
    const ComplexF *ep = (const ComplexF *)&e_v[0];
    ComplexF *o = (ComplexF *)&out_v[0];
    accelerator_for(idx,sites*nbasis,1,{
	const uint64_t j = idx/nbasis;
	const uint64_t i = idx%nbasis;
	if ( j < nE ) {
	  const uint64_t ss = ord[b0+j];
	  const ComplexF *row = m + ss*nbasis*nbasis + i;
	  const ComplexF *v   = ep + ss*nbasis;
	  ComplexF sum = ap[ss*nbasis+i];
	  for(int k=0;k<nbasis;k++) sum = sum + row[k*nbasis]*v[k];
	  o[ss*nbasis+i] = sum;
	} else {
	  o[(uint64_t)ord[b1+(j-nE)]*nbasis+i] = ComplexF(0.0f,0.0f);
	}
      });
  }

  ////////////////////////////////////////////////////////////////////
  // How far the elimination is from exact, with full applying A + shift: the
  // larger of |(b - A x) - (b_e' - S y)| / |b|, for x = Reconstruct(b,y) and
  // b_e' = Prepare(b), and of the same difference between Residual and Op.
  // The rounding of the 16-bit blocks if the matrices, the neighbours and the
  // parities are right.  y0 is any field; its even sites are used.
  ////////////////////////////////////////////////////////////////////
  RealD Defect(LinearOperatorBase<Field> &full,const Field &b,const Field &y0)
  {
    long long *tally = count;
    count = nullptr;
    Field y(b.Grid()), x(b.Grid()), r(b.Grid()), be(b.Grid()), re(b.Grid()), d(b.Grid());
    x = Zero();
    AddDiagonal(y0,x,y);
    Prepare(b,be);
    Op(y,re);
    re = be - re;                           // b_e' - S y
    Residual(be,y,r);
    d = r - re;
    const RealD residual = std::sqrt(norm2(d)/norm2(b));
    Reconstruct(b,y,x);
    full.Op(x,r);
    d = b - r;
    d = d - re;
    const RealD elimination = std::sqrt(norm2(d)/norm2(b));
    count = tally;
    return std::max(residual,elimination);
  }

  uint64_t DeviceBytes(void) const
  {
    return G.size()*sizeof(HalfComplex) + Gscale.size()*sizeof(float)
         + (X.size()+Xinv.size())*sizeof(ComplexF)
         + (order.size()+nbr.size()+gather[0].size()+gather[1].size())*sizeof(int32_t);
  }

  void AdjOp(const Field &,Field &)   override { GRID_ASSERT(0); }
  void HermOp(const Field &,Field &)  override { GRID_ASSERT(0); }
  void HermOpAndNorm(const Field &,Field &,RealD &,RealD &) override { GRID_ASSERT(0); }
  void OpDiag(const Field &,Field &)  override { GRID_ASSERT(0); }
  void OpDir(const Field &,Field &,int,int) override { GRID_ASSERT(0); }
  void OpDirAll(const Field &,std::vector<Field> &) override { GRID_ASSERT(0); }
};

//////////////////////////////////////////////////////////////////////
// One two-level cycle for S y = in, the steps of MrhsCoarseThreeLevelPrec:
// y0 = in, a correction from the next level, a post-smoother.  The correction
// solves A e = (r,0) on the next level, whose even part is X_ee^-1 S^-1 r, so
// the correction to y is X_ee e_e.
//////////////////////////////////////////////////////////////////////
template<class EvenOddOp,class CoarseField,class CoarseCoarseField>
class EvenOddCoarseCycle : public LinearFunction<CoarseField> {
public:
  using LinearFunction<CoarseField>::operator();
  EvenOddOp                         &_Op;
  LinearFunction<CoarseField>       &_Smoother;
  MultiRHSBlockProject<CoarseField> &_Projector;
  LinearFunction<CoarseCoarseField> &_CoarseCoarseSolve;
  CoarseField v1, v2;
  CoarseCoarseField csrc, csol;

  EvenOddCoarseCycle(EvenOddOp &Op,LinearFunction<CoarseField> &Smoother,
		     MultiRHSBlockProject<CoarseField> &Projector,
		     LinearFunction<CoarseCoarseField> &CoarseCoarseSolve,
		     GridBase *one,GridBase *coarse_one)
    : _Op(Op),_Smoother(Smoother),_Projector(Projector),_CoarseCoarseSolve(CoarseCoarseSolve),
      v1(one),v2(one),csrc(coarse_one),csol(coarse_one) {}

  void operator()(const CoarseField &in,CoarseField &out) override
  {
    GRID_TRACE("EvenOddCoarseCycle");
    _Op.Residual(in,in,v1);
    _Projector.blockProject(v1,csrc);
    _CoarseCoarseSolve(csrc,csol);
    _Projector.blockPromote(v1,csol);
    _Op.AddDiagonal(in,v1,out);
    _Op.Residual(in,out,v1);
    _Smoother(v1,v2);
    add(out,out,v2);
  }
};

//////////////////////////////////////////////////////////////////////
// A x = b through the even system.  Solver solves S y = b_e' from a zero guess.
//////////////////////////////////////////////////////////////////////
template<class EvenOddOp,class Field>
class EvenOddCoarseSolve : public LinearFunction<Field> {
public:
  using LinearFunction<Field>::operator();
  EvenOddOp             &_Op;
  LinearFunction<Field> &_Solver;
  Field be, y;

  EvenOddCoarseSolve(EvenOddOp &Op,LinearFunction<Field> &Solver,GridBase *one)
    : _Op(Op),_Solver(Solver),be(one),y(one) {}

  void operator()(const Field &b,Field &x) override
  {
    GRID_TRACE("EvenOddCoarseSolve");
    _Op.Prepare(b,be);
    y = Zero();
    _Solver(be,y);
    _Op.Reconstruct(b,y,x);
  }
};

NAMESPACE_END(Grid);

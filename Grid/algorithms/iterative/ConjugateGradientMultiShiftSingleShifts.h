/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./lib/algorithms/iterative/ConjugateGradientMultiShiftSingleShifts.h

    Copyright (C) 2026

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
#ifndef GRID_CONJUGATE_GRADIENT_MULTI_SHIFT_SINGLE_SHIFTS_H
#define GRID_CONJUGATE_GRADIENT_MULTI_SHIFT_SINGLE_SHIFTS_H

NAMESPACE_BEGIN(Grid);

// A variant of ConjugateGradientMultiShiftMixedPrec (same interface, same recurrences, the matrix
// multiplication in single precision) in which the search directions and the solution increments
// of all shifts are single-precision fields as well: half the memory traffic of the per-shift
// updates, and no precision change around the matrix.
//
// Every ReliableUpdateFreq iterations the increments are added to the double-precision solutions
// and zeroed, which limits the rounding of the accumulation to that of one interval's increments,
// and the residual of the lowest shift is replaced by its true residual from the double-precision
// operator. Only the lowest shift can be corrected that way: the rounding of the single-precision
// matrix and directions enters each shifted system differently, so the true residuals of the
// shifted systems stop following their iterated ones at a level set by that rounding.
//
// After the loop, for each shift, the true residual is computed in double precision; while it is
// above the tolerance a single-precision CG on (A + shift) e = r reduces it to below the target
// and e is added to the solution (defect correction), then the true residual is computed again.
// After MaxRefinePasses such corrections a double-precision CG finishes the shift. A shift is
// returned only at a double-precision true residual at or below its tolerance; otherwise the
// solver asserts. A loop that reaches MaxIterationsMshift hands what it has to this step.
//
// The linear algebra of a loop iteration is three kernels: the primary search direction before
// the matrix, then InnerProductNormShift and ShiftUpdatesAxpyNorm below. Each computes, site by
// site and sum by sum, what the Lattice calls it replaces compute; with FuseInnerProducts or
// FuseShiftUpdates false the solver makes those calls instead, for comparison.

namespace ConjugateGradientMultiShiftSingleShiftsSupport {

  // The two inner products of an iteration, and the shift of the matrix result, in one pass:
  //   ip = innerProduct(p,mmp),  nrm = norm2(p),  mmp = shift*p + mmp
  // The kernel writes, for both, the per-site products innerProduct writes (for the norm p is
  // read through two views, as norm2 reads it). Each is summed on the device by the routine
  // innerProduct uses, one sum per quantity: a device sum is partitioned by the size of the
  // summed object, so one sum of a pair would add the sites in another order. The ranks are
  // summed by one GlobalSumP2P of the pair, which adds element by element in the order of the
  // scalar call.
  struct InnerPair {
    ComplexD v[2];
    InnerPair operator+(const InnerPair &o) const
    {
      InnerPair s;
      s.v[0] = v[0] + o.v[0];
      s.v[1] = v[1] + o.v[1];
      return s;
    }
  };

  template<class vobj>
  inline void InnerProductNormShift(ComplexD &ip, RealD &nrm, RealD shift, const Lattice<vobj> &p, Lattice<vobj> &mmp)
  {
    conformable(p,mmp);
    typedef decltype(innerProduct(vobj(),vobj())) inner_t;

    GridBase *grid = p.Grid();
    const uint64_t nsimd = grid->Nsimd();
    const uint64_t sites = grid->oSites();

    // Two per-site arrays, one after the other, in the reductions' persistent scratch
    inner_t *partial = ReductionScratch<inner_t>(ReductionScratchSites,2*sites);
    InnerPair pair;
    {
      autoView( p_v   , p,   AcceleratorRead);
      autoView( q_v   , p,   AcceleratorRead);
      autoView( mmp_v , mmp, AcceleratorWrite);
      accelerator_forNB( ss, sites, nsimd,{
	  auto x_l = p_v(ss);
	  auto y_l = mmp_v(ss);
	  coalescedWrite(partial[ss],innerProduct(x_l,y_l));
	  auto u_l = p_v(ss);
	  auto v_l = q_v(ss);
	  coalescedWrite(partial[sites+ss],innerProduct(u_l,v_l));
	  auto tmp = shift*coalescedRead(p_v[ss])+coalescedRead(mmp_v[ss]);
	  coalescedWrite(mmp_v[ss],tmp);
      });
      acceleratorFenceComputeStream();
      pair.v[0] = TensorRemove(sumD(partial,sites));
      pair.v[1] = TensorRemove(sumD(partial+sites,sites));
    }
    grid->GlobalSumP2P(pair);
    ip  = pair.v[0];
    nrm = real(pair.v[1]);
  }

  // Data pointers and coefficients of up to B shifts, passed to the kernel by value
  template<class vobj,int B>
  struct ShiftUpdatePack {
    vobj  *p[B];     // search direction
    vobj  *x[B];     // solution increment
    RealD  zr[B];    // p = zr*r + ap*p, where newp is set
    RealD  ap[B];
    RealD  bx[B];    // x = bx*p + x
    int    newp[B];
  };

  // The updates that follow the step length of an iteration, in one kernel. For every shift j of
  // the list, in the order and with the expressions of the Lattice calls:
  //   if newp[j]:  p[j] = zr[j]*r + ap[j]*p[j]      (axpby)
  //   x[j] = bx[j]*p[j] + x[j]                      (axpy)
  // and then r = br*mmp + r, returning its norm2 (axpy_norm). r is read once for all shifts and
  // each p[j] once for both of its updates. Lists longer than 16 go in chunks; the residual is
  // updated by the last one.
  template<class vobj>
  inline RealD ShiftUpdatesAxpyNorm(const std::vector<Lattice<vobj> *> &p, const std::vector<Lattice<vobj> *> &x,
				    const std::vector<RealD> &zr, const std::vector<RealD> &ap,
				    const std::vector<RealD> &bx, const std::vector<int> &newp,
				    Lattice<vobj> &r, RealD br, const Lattice<vobj> &mmp)
  {
    const int B = 16;
    typedef decltype(r.View(AcceleratorWrite)) View;
    typedef decltype(innerProduct(vobj(),vobj())) inner_t;

    const int m = p.size();
    GRID_ASSERT((int)x.size()==m && (int)zr.size()==m && (int)ap.size()==m && (int)bx.size()==m && (int)newp.size()==m);
    conformable(r,mmp);

    GridBase *grid = r.Grid();
    const uint64_t nsimd = grid->Nsimd();
    const uint64_t sites = grid->oSites();

    inner_t *inner_tmp_v = ReductionScratch<inner_t>(ReductionScratchSites,sites);
    const RealD one = 1.0;
    RealD nrm;
    {
      autoView( r_v   , r,   AcceleratorWrite);
      autoView( mmp_v , mmp, AcceleratorRead);
      std::vector<View> views;
      views.reserve(2*m);
      int j0 = 0;
      do {
	const int mm   = std::min(B,m-j0);
	const int last = (j0+mm >= m);
	ShiftUpdatePack<vobj,B> pk;
	for(int j=0;j<B;j++){
	  pk.p[j] = nullptr; pk.x[j] = nullptr;
	  pk.zr[j] = 0.0; pk.ap[j] = 0.0; pk.bx[j] = 0.0; pk.newp[j] = 0;
	}
	for(int j=0;j<mm;j++){
	  conformable(*p[j0+j],r);
	  conformable(*x[j0+j],r);
	  views.push_back(p[j0+j]->View(AcceleratorWrite));
	  pk.p[j] = &views.back()[0];
	  views.push_back(x[j0+j]->View(AcceleratorWrite));
	  pk.x[j] = &views.back()[0];
	  pk.zr[j] = zr[j0+j]; pk.ap[j] = ap[j0+j]; pk.bx[j] = bx[j0+j]; pk.newp[j] = newp[j0+j];
	}
	accelerator_forNB( ss, sites, nsimd,{
	    auto r_l = r_v(ss);
	    for(int j=0;j<mm;j++){
	      auto p_l = coalescedRead(pk.p[j][ss]);
	      if ( pk.newp[j] ) {
		p_l = pk.zr[j]*r_l+pk.ap[j]*p_l;
		coalescedWrite(pk.p[j][ss],p_l);
	      }
	      auto x_l = pk.bx[j]*p_l+coalescedRead(pk.x[j][ss]);
	      coalescedWrite(pk.x[j][ss],x_l);
	    }
	    if ( last ) {
	      auto tmp = br*mmp_v(ss)+one*r_l;
	      coalescedWrite(inner_tmp_v[ss],innerProduct(tmp,tmp));
	      coalescedWrite(r_v[ss],tmp);
	    }
	});
	j0 += mm;
      } while ( j0 < m );
      acceleratorFenceComputeStream();
      nrm = real(TensorRemove(sumD(inner_tmp_v,sites)));
      for(auto &v : views) v.ViewClose();
    }
    grid->GlobalSum(nrm);
    return nrm;
  }
}

template<class FieldD, class FieldF,
	 typename std::enable_if< getPrecision<FieldD>::value == 2, int>::type = 0,
	 typename std::enable_if< getPrecision<FieldF>::value == 1, int>::type = 0>
class ConjugateGradientMultiShiftSingleShifts : public OperatorMultiFunction<FieldD>,
						public OperatorFunction<FieldD>
{
public:

  using OperatorFunction<FieldD>::operator();

  Integer MaxIterationsMshift;  // of the multishift loop
  Integer MaxIterations;        // of one CG of the refinement
  int     MaxRefinePasses;      // single-precision corrections per shift before the double-precision CG
  Integer IterationsToComplete; // Number of iterations the multishift loop took. Filled in upon completion
  Integer RefineIterations;     // single-precision CG iterations of the refinement, all shifts
  int     ShiftsRefined;        // shifts that needed a correction
  std::vector<int> IterationsToCompleteShift;  // Iterations for this shift
  std::vector<RealD> LoopResidualShift;        // true residual of this shift after the loop
  std::vector<RealD> TrueResidualShift;        // true residual of this shift as returned
  MultiShiftFunction shifts;

  int ReliableUpdateFreq; //number of iterations between reliable updates

  bool FuseInnerProducts;      // InnerProductNormShift; false: innerProduct, norm2 and axpy
  bool FuseShiftUpdates;       // ShiftUpdatesAxpyNorm; false: an axpby and an axpy per shift, axpy_norm
  bool RefineCGTrueResidual;   // the refinement CGs end with their own (single-precision) true
                               // residual; not needed, the double-precision one is computed next

  GridBase* SinglePrecGrid; //Grid for single-precision fields
  LinearOperatorBase<FieldF> &Linop_f; //single precision

  ConjugateGradientMultiShiftSingleShifts(Integer maxit, const MultiShiftFunction &_shifts,
					  GridBase* _SinglePrecGrid, LinearOperatorBase<FieldF> &_Linop_f,
					  int _ReliableUpdateFreq) :
    MaxIterationsMshift(maxit), MaxIterations(20000), MaxRefinePasses(8),
    IterationsToComplete(0), RefineIterations(0), ShiftsRefined(0),
    IterationsToCompleteShift(_shifts.order,0),
    LoopResidualShift(_shifts.order,0.0),
    TrueResidualShift(_shifts.order,0.0),
    shifts(_shifts), ReliableUpdateFreq(_ReliableUpdateFreq),
    FuseInnerProducts(true), FuseShiftUpdates(true), RefineCGTrueResidual(false),
    SinglePrecGrid(_SinglePrecGrid), Linop_f(_Linop_f)
  {
    GRID_ASSERT(ReliableUpdateFreq > 0);
  }

  void operator() (LinearOperatorBase<FieldD> &Linop, const FieldD &src, FieldD &psi)
  {
    GridBase *grid = src.Grid();
    int nshift = shifts.order;
    std::vector<FieldD> results(nshift,grid);
    (*this)(Linop,src,results,psi);
  }
  void operator() (LinearOperatorBase<FieldD> &Linop, const FieldD &src, std::vector<FieldD> &results, FieldD &psi)
  {
    int nshift = shifts.order;

    (*this)(Linop,src,results);

    psi = shifts.norm*src;
    for(int i=0;i<nshift;i++){
      psi = psi + shifts.residues[i]*results[i];
    }

    return;
  }

  void operator() (LinearOperatorBase<FieldD> &Linop_d, const FieldD &src_d, std::vector<FieldD> &psi_d)
  {
    GRID_TRACE("ConjugateGradientMultiShiftSingleShifts");
    typedef ConjugateGradientMultiShiftMixedPrecSupport::ShiftedLinop<FieldD> ShiftedLinopD;
    typedef ConjugateGradientMultiShiftMixedPrecSupport::ShiftedLinop<FieldF> ShiftedLinopF;

    GridBase *DoublePrecGrid = src_d.Grid();

    ////////////////////////////////////////////////////////////////////////
    // Convenience references to the info stored in "MultiShiftFunction"
    ////////////////////////////////////////////////////////////////////////
    int nshift = shifts.order;
    std::vector<RealD> &mass(shifts.poles);
    std::vector<RealD> &mresidual(shifts.tolerances);

    GRID_ASSERT(psi_d.size()==nshift);
    GRID_ASSERT(mass.size()==nshift);
    GRID_ASSERT(mresidual.size()==nshift);

    const int primary =0;
    // Check lightest mass
    for(int s=0;s<nshift;s++){
      GRID_ASSERT( mass[s]>= mass[primary] );
    }

    const int cb = src_d.Checkerboard();
    const RealD ssq = norm2(src_d);
    IterationsToComplete = 0;
    RefineIterations = 0;
    ShiftsRefined = 0;

    // Handle trivial case of zero src.
    if( ssq == 0. ){
      for(int s=0;s<nshift;s++){
	psi_d[s] = Zero();
	psi_d[s].Checkerboard() = cb;
	IterationsToCompleteShift[s] = 0;
	LoopResidualShift[s] = 0.;
	TrueResidualShift[s] = 0.;
      }
      return;
    }

    precisionChangeWorkspace pc_wk_s_to_d(DoublePrecGrid,SinglePrecGrid);
    precisionChangeWorkspace pc_wk_d_to_s(SinglePrecGrid,DoublePrecGrid);

    std::vector<RealD>  rsq(nshift);  // target residual of each shift, squared
    for(int s=0;s<nshift;s++){
      rsq[s] = ssq * mresidual[s] * mresidual[s];
    }

    FieldD r_d(DoublePrecGrid);
    FieldD tmp_d(DoublePrecGrid);
    FieldF r_f(SinglePrecGrid);
    FieldF mmp_f(SinglePrecGrid);
    std::vector<FieldF> ps_f (nshift, SinglePrecGrid); // Search directions (single precision)
    std::vector<FieldF> psi_f(nshift, SinglePrecGrid); // Solution increments since the last update (single precision)

    std::vector<RealD>  bs(nshift);
    std::vector<std::array<RealD,2> >  z(nshift);
    std::vector<int>     converged(nshift,0);

    ///////////////////////////////////////
    // Timers
    ///////////////////////////////////////
    GridStopWatch AXPYTimer, MatrixTimer, SolverTimer, UpdateTimer, RefineTimer;

    SolverTimer.Start();

    // Wire guess to zero
    // Residuals "r" are src
    // First search direction "p" is also src
    precisionChange(r_f, src_d, pc_wk_d_to_s);
    for(int s=0;s<nshift;s++){
      ps_f[s] = r_f;
      psi_d[s] = Zero();
      psi_d[s].Checkerboard() = cb;
    }

    //Primary shift fields CG iteration; the primary search direction is ps_f[0]
    RealD a,b,c,d;
    RealD cp,bp; //prev

    cp = ssq;

    //MdagM+m[0]
    MatrixTimer.Start();
    Linop_f.HermOp(ps_f[0],mmp_f);
    MatrixTimer.Stop();

    AXPYTimer.Start();
    d = real(innerProduct(ps_f[0],mmp_f)) + mass[0]*norm2(ps_f[0]);
    axpy(mmp_f,mass[0],ps_f[0],mmp_f);

    b = -cp /d;

    // Set up the various shift variables
    int       iz=0;
    z[0][1-iz] = 1.0;
    z[0][iz]   = 1.0;
    bs[0]      = b;
    for(int s=1;s<nshift;s++){
      z[s][1-iz] = 1.0;
      z[s][iz]   = 1.0/( 1.0 - b*(mass[s]-mass[0]));
      bs[s]      = b*z[s][iz];
    }

    // The first increments use the source, which r_f still holds
    for(int s=0;s<nshift;s++) {
      axpby(psi_f[s],0.,-bs[s],r_f,r_f);
    }

    // r += b[0] A.p[0]
    // c= norm(r)
    c=axpy_norm(r_f,b,mmp_f,r_f);
    AXPYTimer.Stop();

    // Add the increments of shift s to its double-precision solution and zero them
    auto flush = [&](int s) {
      precisionChange(tmp_d, psi_f[s], pc_wk_s_to_d);
      axpy(psi_d[s],1.0,tmp_d,psi_d[s]);
      psi_f[s] = Zero();
    };

    // Coefficients of the shifted search directions, p[s] = zr[s] r + ap[s] p[s], and the
    // list of the fused updates
    std::vector<RealD> zr(nshift,0.0), ap(nshift,0.0);
    std::vector<FieldF *> up_p, up_x;
    std::vector<RealD> up_zr, up_ap, up_bx;
    std::vector<int> up_newp;

    // Iteration loop
    int k;
    bool all_converged = false;

    for (k=1;k<=MaxIterationsMshift && !all_converged;k++){

      a = c /cp;
      AXPYTimer.Start();
      axpy(ps_f[0],a,ps_f[0],r_f);
      // The shifted directions do not enter the matrix: with FuseShiftUpdates they are updated
      // after it, with their solution increments
      for(int s=1;s<nshift;s++){
	if ( ! converged[s] ) {
	  zr[s] = z[s][iz];
	  ap[s] = a *z[s][iz]*bs[s] /(z[s][1-iz]*b);
	  if ( !FuseShiftUpdates ) axpby(ps_f[s],zr[s],ap[s],r_f,ps_f[s]);
	}
      }
      AXPYTimer.Stop();

      cp=c;
      MatrixTimer.Start();
      Linop_f.HermOp(ps_f[0],mmp_f);
      MatrixTimer.Stop();

      AXPYTimer.Start();
      RealD pAp, pp;
      if ( FuseInnerProducts ) {
	ComplexD ip;
	ConjugateGradientMultiShiftSingleShiftsSupport::InnerProductNormShift(ip,pp,mass[0],ps_f[0],mmp_f);
	pAp = real(ip);
      } else {
	pAp = real(innerProduct(ps_f[0],mmp_f));
	pp  = norm2(ps_f[0]);
	axpy(mmp_f,mass[0],ps_f[0],mmp_f);
      }
      d = pAp + mass[0]*pp;

      bp=b;
      b=-cp/d;

      // Toggle the recurrence history
      bs[0] = b;
      iz = 1-iz;
      for(int s=1;s<nshift;s++){
	if((!converged[s])){
	  RealD z0 = z[s][1-iz];
	  RealD z1 = z[s][iz];
	  z[s][iz] = z0*z1*bp
	    / (b*a*(z1-z0) + z1*bp*(1- (mass[s]-mass[0])*b));
	  bs[s] = b*z[s][iz]/z0; // NB sign  rel to Mike
	}
      }

      //Update single precision solution increments, then the residual
      if ( FuseShiftUpdates ) {
	up_p.clear(); up_x.clear(); up_zr.clear(); up_ap.clear(); up_bx.clear(); up_newp.clear();
	for(int s=0;s<nshift;s++){
	  if( (!converged[s]) ) {
	    up_p.push_back(&ps_f[s]);
	    up_x.push_back(&psi_f[s]);
	    up_zr.push_back(zr[s]);
	    up_ap.push_back(ap[s]);
	    up_bx.push_back(-bs[s]);
	    up_newp.push_back(s>0);
	  }
	}
	c = ConjugateGradientMultiShiftSingleShiftsSupport::ShiftUpdatesAxpyNorm(up_p,up_x,up_zr,up_ap,up_bx,up_newp,r_f,b,mmp_f);
      } else {
	for(int s=0;s<nshift;s++){
	  if( (!converged[s]) ) {
	    axpy(psi_f[s],-bs[s],ps_f[s],psi_f[s]);
	  }
	}
	c = axpy_norm(r_f,b,mmp_f,r_f);
      }
      AXPYTimer.Stop();

      //Perform reliable update if necessary
      if(k % ReliableUpdateFreq == 0){
	UpdateTimer.Start();
	for(int s=0;s<nshift;s++){
	  if( (!converged[s]) ) flush(s);
	}
	//Replace r with true residual of the lowest shift, while that shift is still being
	//updated (afterwards its solution, and so its true residual, no longer changes)
	if( (!converged[0]) ) {
	  Linop_d.HermOp(psi_d[0],tmp_d);
	  axpy(tmp_d,mass[0],psi_d[0],tmp_d);
	  c = axpy_norm(r_d, -1.0, tmp_d, src_d);
	  precisionChange(r_f, r_d, pc_wk_d_to_s);
	}
	UpdateTimer.Stop();
      }

      // Convergence checks
      all_converged = true;
      for(int s=0;s<nshift;s++){

	if ( (!converged[s]) ){
	  IterationsToCompleteShift[s] = k;

	  RealD css  = c * z[s][iz]* z[s][iz];

	  if(css<rsq[s]){
	    converged[s]=1;
	    UpdateTimer.Start();
	    flush(s);
	    UpdateTimer.Stop();
	  } else {
	    all_converged=false;
	  }

	}
      }
    }
    IterationsToComplete = k-1;

    if ( !all_converged ){
      std::cout<<GridLogMessage<< "ConjugateGradientMultiShiftSingleShifts: Not all shifts have converged iteration "<<IterationsToComplete<<std::endl;
    }
    for(int s=0;s<nshift;s++){
      if( (!converged[s]) ) flush(s);
    }
    SolverTimer.Stop();

    // Check answers, and refine those above their tolerance
    RefineTimer.Start();
    FieldF x_f(SinglePrecGrid);
    ConjugateGradient<FieldF> CG_f(1.0, MaxIterations, false);
    CG_f.ComputeTrueResidual = RefineCGTrueResidual;
    for(int s=0; s < nshift; s++) {
      ShiftedLinopD Linop_shift_d(Linop_d, mass[s]);
      ShiftedLinopF Linop_shift_f(Linop_f, mass[s]);
      bool corrected = false;
      for(int pass=0;;pass++){
	Linop_shift_d.HermOp(psi_d[s],tmp_d);
	RealD rn = axpy_norm(r_d,-1.0,tmp_d,src_d);
	TrueResidualShift[s] = std::sqrt(rn/ssq);
	if ( pass==0 ) LoopResidualShift[s] = TrueResidualShift[s];
	if ( rn <= rsq[s] ) break;

	if ( pass == MaxRefinePasses ) {
	  // Single-precision corrections have stopped helping: a double-precision CG from the
	  // current solution, to a little under the tolerance so that the true residual lands
	  // at or below it
	  std::cout<<GridLogMessage<<"ConjugateGradientMultiShiftSingleShifts: shift["<<s<<"] true residual "<< TrueResidualShift[s]
		   << " target " << mresidual[s] << " after "<<pass<<" corrections: double precision CG"<<std::endl;
	  ConjugateGradient<FieldD> CG_d(0.9*mresidual[s], MaxIterations);
	  CG_d(Linop_shift_d, src_d, psi_d[s]);
	  Linop_shift_d.HermOp(psi_d[s],tmp_d);
	  rn = axpy_norm(r_d,-1.0,tmp_d,src_d);
	  TrueResidualShift[s] = std::sqrt(rn/ssq);
	  if ( rn > rsq[s] ) {
	    std::cout<<GridLogError<<"ConjugateGradientMultiShiftSingleShifts: shift["<<s<<"] true residual "<< TrueResidualShift[s]
		     << " target " << mresidual[s] << " after the double precision CG"<<std::endl;
	    GRID_ASSERT(0);
	  }
	  corrected = true;
	  break;
	}

	// Solve for the correction to half the squared target, so that one pass normally suffices
	precisionChange(r_f, r_d, pc_wk_d_to_s);
	x_f = Zero();
	x_f.Checkerboard() = cb;
	CG_f.Tolerance = std::sqrt(0.5*rsq[s]/rn);
	CG_f(Linop_shift_f, r_f, x_f);
	RefineIterations += CG_f.IterationsToComplete;
	precisionChange(tmp_d, x_f, pc_wk_s_to_d);
	axpy(psi_d[s],1.0,tmp_d,psi_d[s]);
	corrected = true;
      }
      if ( corrected ) ShiftsRefined++;
      std::cout<<GridLogMessage<<"ConjugateGradientMultiShiftSingleShifts: shift["<<s<<"] iterations "<<IterationsToCompleteShift[s]
	       <<" true residual "<< LoopResidualShift[s] << " refined to " << TrueResidualShift[s]
	       << " target " << mresidual[s] << std::endl;
    }
    RefineTimer.Stop();

    std::cout << GridLogMessage << "ConjugateGradientMultiShiftSingleShifts: Time Breakdown for body"<<std::endl;
    std::cout << GridLogMessage << "\tSolver    " << SolverTimer.Elapsed()     <<" iterations "<<IterationsToComplete<<std::endl;
    std::cout << GridLogMessage << "\t\tAXPY    " << AXPYTimer.Elapsed()     <<std::endl;
    std::cout << GridLogMessage << "\t\tMatrix    " << MatrixTimer.Elapsed()     <<std::endl;
    std::cout << GridLogMessage << "\t\tReliable update " << UpdateTimer.Elapsed()     <<std::endl;
    std::cout << GridLogMessage << "\tRefinement " << RefineTimer.Elapsed() <<" shifts "<<ShiftsRefined<<" iterations "<<RefineIterations<<std::endl;
    std::cout << GridLogMessage << "\tSolver+Refinement " << SolverTimer.Elapsed() + RefineTimer.Elapsed() << std::endl;
  }

};
NAMESPACE_END(Grid);
#endif

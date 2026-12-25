/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid 

    Source file: ./lib/algorithms/iterative/PrecGeneralisedConjugateResidual.h

    Copyright (C) 2015

Author: Azusa Yamaguchi <ayamaguc@staffmail.ed.ac.uk>
Author: Peter Boyle <paboyle@ph.ed.ac.uk>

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
#ifndef GRID_PREC_GCR_NON_HERM_H
#define GRID_PREC_GCR_NON_HERM_H
#include <Grid/algorithms/iterative/GCRCoefficients.h>

///////////////////////////////////////////////////////////////////////////////////////////////////////
//VPGCR Abe and Zhang, 2005.
//INTERNATIONAL JOURNAL OF NUMERICAL ANALYSIS AND MODELING
//Computing and Information Volume 2, Number 2, Pages 147-161
//NB. Likely not original reference since they are focussing on a preconditioner variant.
//    but VPGCR was nicely written up in their paper
///////////////////////////////////////////////////////////////////////////////////////////////////////
NAMESPACE_BEGIN(Grid);

#define GCRLogLevel std::cout << GridLogMessage <<std::string(level,'\t')<< name<<" "

template<class Field>
class PrecGeneralisedConjugateResidualNonHermitian : public LinearFunction<Field> {
public:
  using LinearFunction<Field>::operator();

  PrecGeneralisedConjugateResidualNonHermitian(RealD tol,Integer maxit,LinearOperatorBase<Field> &_Linop,LinearFunction<Field> &Prec,int _mmax,int _nstep) :
    Tolerance(tol),
    MaxIterations(maxit),
    mmax(_mmax),
    nstep(_nstep),
    Preconditioner(Prec),
    Linop(_Linop)
  {
    Level(1);
    verbose=1;
    trivial_prec = Preconditioner.isTrivial();
  };

  // The name is also the trace range's, so a profile separates the four
  // instances (Fouter, Fsmoother, Couter, Csmoother) that otherwise nest
  // indistinguishably as one shared range.
  void Name(std::string _name) { name = _name; trace_step = name + " PGCR_step"; };

  void Level(int n) { Name("Level " + std::to_string(n)); level = n; }

  void SetZeroGuess(int z) { ZeroGuess = z; };

  // Change the orthogonalisation window (the constructor's mmax) between
  // solves.  The history keeps the largest window used, so going back and
  // forth allocates nothing.
  void SetWindow(int m) { GRID_ASSERT(m>=1); mmax = m; if(Recorder) Recorder->mmax = m; };

  // Steps taken by the last solve.
  int  Steps(void) const { return steps; };

  // Coefficient logging: one line per step with the step length a_k and the
  // orthogonalisation coefficients b_{k,j}.  These are the data from which a
  // FIXED polynomial smoother can be harvested: if they are stable from call
  // to call, the adaptive GCR can be replaced by a stationary p(A) with the
  // same applies and no reductions.  Off by default; boss rank prints.
  void LogCoefficients(int l) { LogCoeffs = l; };

  // Optional recorder of the per-step coefficients (means over calls), for
  // replay by GCRReplaySmoother (Smoothers.h).  Records only; no effect on
  // the iteration.
  void SetCoefficientRecorder(GCRCoefficients *r) { Recorder = r; if(r) r->mmax = mmax; };

  // Free the persistent history (e.g. when this solver is replaced by a
  // replayed polynomial): re-made on the next call if ever needed again.
  void ReleaseHistory(void) { q.clear(); p.clear(); qq.clear(); work.clear(); hist_grid = nullptr; };

  // Global reductions per step.  Each is a collective over all ranks whose
  // cost is latency, not volume, so where the local volume is small (the
  // coarse levels of a multigrid on many nodes) they, not the arithmetic,
  // set the cost of a step.
  //
  //   GCRReduceStandard    <q,r>; |r|^2 from axpy_norm; <q_j,q> over the
  //                        window (none for mmax 1); |q|^2: up to four
  //                        reductions per step.
  //   GCRReduceRecurrence  as Standard, but the new residual norm is
  //                        |r - a q|^2 = |r|^2 - |<q,r>|^2/|q|^2 from scalars
  //                        in hand: one fewer.  The iterates are those of
  //                        Standard; only the norm that decides when to stop
  //                        is computed instead of measured, and it drifts.
  //   GCRReduceFused       one reduction per step.  The new direction
  //                        qt = A Prec(r) is reduced before it is
  //                        orthogonalised: one GlobalSumVector returns
  //                        c_j = <q_j,qt>, |qt|^2, <r,qt>, t_j = <q_j,r> and
  //                        |r|^2.  Then, with b_j = -c_j/|q_j|^2 as before,
  //                          q     = qt + sum_j b_j q_j
  //                          |q|^2 = |qt|^2 - sum_j |c_j|^2/|q_j|^2
  //                          <q,r> = <qt,r> + sum_j conj(b_j) t_j
  //                        (the first identity needs the window orthogonal,
  //                        which the iteration maintains), and the stopping
  //                        norm is the recurrence above from the |r|^2
  //                        measured one step back.  The cycle start's three
  //                        reductions are one, and with a zero guess |src|^2
  //                        is that of r0, so the solve makes nstep reductions
  //                        per cycle.  Same iterates in exact arithmetic;
  //                        rounding differs from Standard.  Where cancellation
  //                        leaves |q|^2 below FusedCancellation |qt|^2, both
  //                        are measured after the update instead, in one more
  //                        reduction (counted by ReductionFallbacks()).
  enum ReductionMode { GCRReduceStandard = 0, GCRReduceRecurrence = 1, GCRReduceFused = 2 };
  void SetReductionMode(int m) { GRID_ASSERT(m>=GCRReduceStandard && m<=GCRReduceFused); Reduce = m; };
  int  GetReductionMode(void) const { return Reduce; };
  // Steps (over the solver's life) whose fused |q|^2 was re-measured.
  uint64_t ReductionFallbacks(void) const { return fallbacks; };
  static constexpr RealD FusedCancellation = 1.0e-2;

private:
  RealD   Tolerance;
  RealD   SSQ;
  Integer MaxIterations;
  int verbose;
  int mmax;
  int nstep;
  int steps;
  int level;
  GridStopWatch PrecTimer;
  GridStopWatch MatTimer;
  GridStopWatch LinalgTimer;
  std::string name;
  std::string trace_step = "PGCR_step";   // name + step; see Name()
  int ZeroGuess  = 0;  // caller contract: guess is always zero => first-cycle r0 = src, skip the apply
  // persistent GCR history (see GCRnStep)
  GridBase           *hist_grid = nullptr;
  std::vector<Field>  q;
  std::vector<Field>  p;
  std::vector<RealD>  qq;
  // Persistent scratch, made with the history: [0] the true residual of
  // operator(), [1] r and [2] Az of GCRnStep.  Allocated per call, these were
  // a device allocation and free each in a multigrid, where the smoothers and
  // coarse solves run thousands of times per solve and the allocation cache
  // misses.  Every use writes the field before reading it.
  std::vector<Field>  work;
  int FirstCycle = 0;
  int  LogCoeffs = 0;
  int  trivial_prec;      // Preconditioner is the identity: p == r, copies fold away
  GCRCoefficients *Recorder = nullptr;
#ifdef GRID_GCR_RESIDUAL_RECURRENCE
  int  Reduce = GCRReduceRecurrence;   // build-wide default, for builds that set the macro
#else
  int  Reduce = GCRReduceStandard;
#endif
  ComplexD rqNext;        // Fused: <q,r> for the next step, from the last reduction
  uint64_t fallbacks = 0;

  LinearFunction<Field>     &Preconditioner;
  LinearOperatorBase<Field> &Linop;

public:

  void operator() (const Field &src, Field &psi){

    //    psi=Zero();
    RealD cp, ssq,rsq;
    // Fused with a zero guess: r0 = src, so |src|^2 arrives with the first
    // cycle's reduction and fixes SSQ and rsq there (SSQ < 0 until then).
    if ( (Reduce==GCRReduceFused) && ZeroGuess ) {
      ssq=-1.0;
      rsq=0.0;
    } else {
      ssq=norm2(src);
      rsq=Tolerance*Tolerance*ssq;
    }
    SSQ=ssq;

    EnsureWork(src.Grid());
    Field &r = work[0];
    r.Checkerboard() = src.Checkerboard();

    PrecTimer.Reset();
    MatTimer.Reset();
    LinalgTimer.Reset();

    GridStopWatch SolverTimer;
    SolverTimer.Start();

    steps=0;
    FirstCycle=1;
    for(int k=0;k<MaxIterations;k++){

      cp=GCRnStep(src,psi,rsq);
      ssq=SSQ;

      GCRLogLevel <<"PGCR("<<mmax<<","<<nstep<<") "<< steps <<" steps cp = "<<sqrt(cp/ssq)<<" target "<<sqrt(rsq/ssq) <<std::endl;

      if(cp<rsq) {

	SolverTimer.Stop();

	// The true residual is for the log line alone (psi is final): one more
	// operator application and a reduction per converged call, so it is
	// computed only when the line is printed.  A multigrid runs its
	// smoothers and coarse solves (this class) thousands of times per solve,
	// with GridLogMessage switched off around them.
	if ( GridLogMessage.isActive() ) {
	  Linop.Op(psi,r);
	  axpy(r,-1.0,src,r);
	  RealD tr = norm2(r);
	  GCRLogLevel<<"PGCR: Converged on iteration " <<steps
		   << " computed residual "<<sqrt(cp/ssq)
		   << " true residual "    <<sqrt(tr/ssq)
		   << " target "           <<Tolerance <<std::endl;

	  GCRLogLevel<<"PGCR Time elapsed: Total  "<< SolverTimer.Elapsed() <<std::endl;
	}
	return;
      }

    }
    GCRLogLevel<<"Variable Preconditioned GCR did not converge"<<std::endl;
    //    GRID_ASSERT(0);
  }

private:
  ////////////////////////////////
  // history for flexible orthog, and the scratch fields
  ////////////////////////////////
  // History arrays are PERSISTENT across calls (allocated once per grid,
  // re-made only if the grid changes or mmax grows).  The per-call form
  // std::vector<Field>(mmax,grid) built a temporary and copy-constructed it
  // mmax times on every restart cycle, a large cost per smoother call.
  // Safe: every entry is written before it is read within a cycle
  // (q[kp],p[kp] assigned before the northog loop can reach them), so no
  // stale content is ever consumed.  The three scratch fields (`work`) follow
  // the same rule and are made with the history; reserve() first, so a
  // reference taken in operator() stays valid across GCRnStep.
  void EnsureWork(GridBase *grid)
  {
    if ( hist_grid != grid || (int)q.size() < mmax || (int)work.size() != 3 ) {
      q.clear(); p.clear(); work.clear();
      q.reserve(mmax); p.reserve(mmax); work.reserve(3);
      for(int i=0;i<mmax;i++){ q.emplace_back(grid); p.emplace_back(grid); }
      for(int i=0;i<3;i++) work.emplace_back(grid);
      qq.assign(mmax, 0.0);
      hist_grid = grid;
    }
  }

  // One reduction for two batches of local inner products:
  // out = [ <a_j,x> for a_j in A , <b_j,y> for b_j in B ].
  void FusedInnerProducts(std::vector<ComplexD> &out,
                          const std::vector<const Field*> &A,const Field &x,
                          const std::vector<const Field*> &B,const Field &y)
  {
    std::vector<ComplexD> ob;
    rankInnerProductMulti(out,A,x);
    rankInnerProductMulti(ob,B,y);
    out.insert(out.end(),ob.begin(),ob.end());
    x.Grid()->GlobalSumVector(&out[0],(int)out.size());
  }

  // rsq is fixed here when operator() deferred it (SSQ < 0, Fused).
  RealD GCRnStep(const Field &src, Field &psi,RealD &rsq){

    RealD cp;
    ComplexD a, b;
    ComplexD rq;

    GridBase *grid = src.Grid();

    // Only r and one scratch for the restart residual; the new p/q directions
    // are produced directly in their persistent history slots.
    EnsureWork(grid);
    Field &r  = work[1];
    Field &Az = work[2];
    r.Checkerboard()  = src.Checkerboard();
    Az.Checkerboard() = src.Checkerboard();
      
    GCRLogLevel<< "PGCR nStep("<<nstep<<")"<<std::endl;

    //////////////////////////////////
    // r0 = src - A x0.  ZeroGuess: on the first cycle x0==0 by caller
    // contract (enforced here), so r0 = src exactly; skip the apply.
    // Restart cycles (psi!=0) always do the full computation.
    //////////////////////////////////
    // The residual is READ through rp and only materialised in r when it is
    // first written, at the k=0 update.  On a zero-guess first cycle r0 IS src,
    // so no copy is made; a restart cycle computes r and rp points at it.
    const Field *rp = &src;
    GRID_ASSERT(nstep>=1);   // psi is first written at k=0; see zero_start below
    int zero_start = (ZeroGuess && FirstCycle);
    if ( !zero_start ) {
      MatTimer.Start();
      Linop.Op(psi,Az);
      MatTimer.Stop();
      LinalgTimer.Start();
      r=src-Az;
      LinalgTimer.Stop();
      rp = &r;
    }
    FirstCycle=0;

    /////////////////////
    // p = Prec(r)
    /////////////////////

    // p[0] = Prec(r), q[0] = A p[0], written straight into the history slots.
    // This copy is forced even for a trivial preconditioner: p[0] is history and
    // must survive while the residual evolves.
    PrecTimer.Start();
    Preconditioner(*rp,p[0]);
    PrecTimer.Stop();

    MatTimer.Start();
    Linop.Op(p[0],q[0]);
    MatTimer.Stop();

    LinalgTimer.Start();

    if ( Reduce==GCRReduceFused ) {
      // |q0|^2, <r0,q0> and |r0|^2 in one reduction.
      std::vector<ComplexD> v;
      FusedInnerProducts(v,{&q[0],rp},q[0],{rp},*rp);
      qq[0]  = real(v[0]);
      rqNext = ComplexD(real(v[1]),-imag(v[1]));   // <q0,r0> = conj(<r0,q0>)
      cp     = real(v[2]);
      if ( SSQ<0.0 ) {
        GRID_ASSERT(zero_start);   // deferred only with a zero guess: r0 = src
        SSQ = cp;
        rsq = Tolerance*Tolerance*cp;
      }
    } else {
      qq[0]= norm2(q[0]);

      cp =norm2(*rp);
    }
    LinalgTimer.Stop();
    GCRLogLevel<< "PGCR true residual "<< sqrt(cp/SSQ)     <<std::endl;

    for(int k=0;k<nstep;k++){
      GRID_TRACE(trace_step.c_str());
      steps++;

      int kp     = k+1;
      int peri_k = k %mmax;
      int peri_kp= kp%mmax;

      LinalgTimer.Start();
      if ( Reduce==GCRReduceFused ) rq = rqNext;   // reduced with this q
      else                          rq = innerProduct(q[peri_k],*rp); // what if rAr not real?
      a = rq/qq[peri_k];
      if ( Recorder ) Recorder->RecordA(k,a);

      // On a zero-guess first step psi is still unwritten, and the update would
      // be a*p added to zero: assign it instead, so psi is never zeroed.
      if ( zero_start && (k==0) ) psi = a*p[peri_k];
      else                        axpy(psi,a,p[peri_k],psi);

      if ( Reduce==GCRReduceStandard ) {
        cp = axpy_norm(r,-a,q[peri_k],*rp);
      } else {
        // |r - a q|^2 = |r|^2 - |<q,r>|^2/|q|^2 with a = <q,r>/|q|^2, so the
        // new residual norm follows from scalars already in hand and the
        // reduction in axpy_norm is not needed.  Recurrence: cp DRIFTS from
        // step to step, re-measured only at a restart; that matters only for
        // an instance driven to a tight tolerance, not for a smoother or a
        // loose coarse solve.  Fused: cp is this one step from the |r|^2
        // measured with the last reduction, so there is no drift.
        // Explicit re/im: ComplexD is thrust::complex under HIP.
        axpy(r,-a,q[peri_k],*rp);
        cp = cp - (real(rq)*real(rq)+imag(rq)*imag(rq))/qq[peri_k];
        if ( cp < 0.0 ) cp = 0.0;          // can undershoot; keeps the log finite
      }
      rp = &r;   // the residual now lives in r; src is untouched from here on
      LinalgTimer.Stop();
      if ( LogCoeffs ) {
        GCRLogLevel<<"coeff["<<k<<"] a=("<<real(a)<<","<<imag(a)<<")"
                   <<" |r|/|r0|="<<sqrt(cp/SSQ)<<std::endl;
      }

      GCRLogLevel<< "PGCR step["<<steps<<"]  resid " << sqrt(cp/SSQ)<<std::endl;

      if((k==nstep-1)||(cp<rsq)){
	return cp;
      }

      // New direction written straight into its history slot: p = Prec(r), q = A p.
      // For a trivial preconditioner p[kp] would only be a copy of the residual,
      // so the operator is applied to the residual directly and the copy folds
      // into the orthogonalisation pass below.
      if ( trivial_prec ) {
        MatTimer.Start();
        Linop.Op(*rp,q[peri_kp]);
        MatTimer.Stop();
      } else {
        PrecTimer.Start();
        Preconditioner(*rp,p[peri_kp]);
        PrecTimer.Stop();
        MatTimer.Start();
        Linop.Op(p[peri_kp],q[peri_kp]);
        MatTimer.Stop();
      }

      LinalgTimer.Start();

      int northog = ((kp)>(mmax-1))?(mmax-1):(kp);  // if more than mmax done, we orthog all mmax history.
      std::ostringstream bs;

      // Classical Gram-Schmidt: every coefficient is taken against the
      // UN-updated new q (so all northog inner products are independent and
      // batchable), then the window is applied.  The coefficient is complex:
      // for a non-Hermitian operator <q_j,Aq> is complex and keeping only the
      // real part left the q's non-orthogonal.
      // Batched: one fused kernel + one reduction for all coefficients,
      // one fused pass per update (independent of mmax).
      std::vector<const Field*> qwin(northog), pwin(northog);
      for(int back=0;back<northog;back++){
	int peri_back=(k-back)%mmax;   	  GRID_ASSERT((k-back)>=0);
	GRID_ASSERT(peri_back!=peri_kp);
	qwin[back] = &q[peri_back];
	pwin[back] = &p[peri_back];
      }
      std::vector<ComplexD> bcoef;
      const int fused = (Reduce==GCRReduceFused);
      RealD    qt2 = 0.0, qqf = 0.0;   // Fused: |qt|^2, and |q|^2 by Pythagoras
      ComplexD rqf;                    // Fused: <q,r> for the next step
      if ( fused ) {
        // Everything the step needs, from the un-orthogonalised qt (in q[peri_kp]):
        //   v[0..n)     c_j = <q_j,qt>        v[n] |qt|^2      v[n+1] <r,qt>
        //   v[n+2+j]    t_j = <q_j,r>         v[2n+2] |r|^2
        const int n = northog;
        std::vector<const Field*> A(qwin), B(qwin);
        A.push_back(&q[peri_kp]); A.push_back(rp);
        B.push_back(rp);
        std::vector<ComplexD> v;
        FusedInnerProducts(v,A,q[peri_kp],B,*rp);
        qt2 = real(v[n]);
        rqf = ComplexD(real(v[n+1]),-imag(v[n+1]));   // <qt,r>
        cp  = real(v[2*n+2]);                         // measured |r|^2
        qqf = qt2;
        bcoef.resize(n);
        for(int back=0;back<n;back++){
          int peri_back=(k-back)%mmax;
          ComplexD c = v[back];
          ComplexD t = v[n+2+back];
          bcoef[back] = -c/qq[peri_back];
          qqf -= (real(c)*real(c)+imag(c)*imag(c))/qq[peri_back];
          rqf += ComplexD(real(bcoef[back]),-imag(bcoef[back]))*t;
        }
      } else {
        innerProductMulti(bcoef,qwin,q[peri_kp]);
        for(int back=0;back<northog;back++){
          int peri_back=(k-back)%mmax;
          bcoef[back] = -bcoef[back]/qq[peri_back];
        }
      }
      if ( LogCoeffs ) for(int back=0;back<northog;back++) bs<<" b["<<back<<"]="<<bcoef[back];
      if ( Recorder && northog ) Recorder->RecordB(k,bcoef);
      // axpyMultiNorm returns |q|^2 from the update pass, so qq is complete here:
      // a separate norm2 would be a second reduction and a second GlobalSum.
      // Fused has it already and updates without a norm.
      if ( northog ) {
        if ( trivial_prec ) axpyMultiFrom(p[peri_kp],*rp,bcoef,pwin);
        else                axpyMulti(p[peri_kp],bcoef,pwin);
        if ( fused ) axpyMulti(q[peri_kp],bcoef,qwin);
        else         qq[peri_kp]=axpyMultiNorm(q[peri_kp],bcoef,qwin);
      } else {
        if ( trivial_prec ) p[peri_kp] = *rp;   // no pass to fold the copy into
        if ( !fused ) qq[peri_kp]=norm2(q[peri_kp]);
      }
      if ( fused ) {
        if ( northog && !(qqf > FusedCancellation*qt2) ) {
          // qt lies close to the window's span: |q|^2 is a difference of
          // nearly equal numbers, so measure it, and <q,r>, after the update.
          std::vector<ComplexD> w;
          std::vector<const Field*> qr{&q[peri_kp],rp};
          innerProductMulti(w,qr,q[peri_kp]);
          qqf = real(w[0]);
          rqf = ComplexD(real(w[1]),-imag(w[1]));
          fallbacks++;
        }
        qq[peri_kp] = qqf;
        rqNext      = rqf;
      }
      if ( LogCoeffs && northog ) {
        GCRLogLevel<<"coeff["<<k<<"]"<<bs.str()<<std::endl;
      }
      LinalgTimer.Stop();
    }
    GRID_ASSERT(0); // never reached
    return cp;
  }
};
NAMESPACE_END(Grid);

#undef GCRLogLevel
#endif

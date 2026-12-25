/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./Grid/algorithms/multigrid/MrhsMixedPrecPGCR.h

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

#include <Grid/algorithms/multigrid/MrhsMultiGrid.h>

#include <cmath>

NAMESPACE_BEGIN(Grid);

//////////////////////////////////////////////////////////////////////
// Mixed-precision mrhs PGCR: the restart cycles of MrhsPGCRNonHermitian
// in FieldF, the residual and the solution in FieldD.
//
//   r = b - A x                                                FieldD
//   until |r| <= tol |b| :
//     e = one cycle (at most nstep steps) for A_F e = r, e_0 = 0    FieldF
//     x = x + e ;  r = b - A x                                 FieldD
//
// PGCR(mmax,nstep) recomputes its residual at every restart and carries
// no direction across it, so the restart is where the precision changes
// at no cost in convergence: the steps are MrhsPGCRNonHermitian's up to
// FieldF rounding inside a cycle.  Convergence is decided on the FieldD
// residual alone.  The preconditioner acts on FieldF; no field changes
// precision inside a cycle.
//
// LinopF must be LinopD in the lower precision.  The cycle's recursion
// predicts the residual it reaches; with another operator (links of
// another gauge field, another mass) the FieldD residual comes out
// larger than predicted.  The solve then stops with Mismatch set, x
// holding the best iterate so far, instead of cycling at a reduced rate
// or without end; the caller chooses what to do.
//////////////////////////////////////////////////////////////////////
template<class FieldD, class FieldF>
class MrhsMixedPrecPGCRNonHermitian {
public:
  RealD Tolerance; Integer MaxIterations;     // restart cycles, as MrhsPGCRNonHermitian
  int ZeroGuess = 0;
  LinearOperatorBase<FieldD> &LinopD;
  MrhsPGCRNonHermitian<FieldF> Cycle;         // one GCRnStep per restart
  GridBase *GridF;
  // The FieldD <-> FieldF site maps, kept by the caller: building one is a
  // host loop over the sites.
  const precisionChangeWorkspace &WsD2F, &WsF2D;

  // Mismatch: no reduction of the FieldD residual by a cycle, or a FieldD
  // residual above MaxRatio times the cycle's own.  The second test is not
  // applied after a cycle that reduced the residual below MinReduction times
  // its start: there FieldF rounding alone can separate the two.
  RealD MaxRatio = 2.0, MinReduction = 1.0e-2;

  // Results of the last call
  int steps = 0;                              // PGCR steps, all cycles
  int ResidualUpdates = 0;                    // FieldD residuals after a cycle
  RealD WorstRatio = 0.0;                     // largest |r|_FieldD / |r|_cycle after a cycle
  int Converged = 0, Mismatch = 0;

  MrhsMixedPrecPGCRNonHermitian(RealD tol,Integer maxit,
                                LinearOperatorBase<FieldD> &_LinopD,LinearOperatorBase<FieldF> &_LinopF,
                                MrhsLinearFunction<FieldF> &PrecF,int _mmax,int _nstep,GridBase *_GridF,
                                const precisionChangeWorkspace &_WsD2F,const precisionChangeWorkspace &_WsF2D)
    : Tolerance(tol),MaxIterations(maxit),LinopD(_LinopD),
      Cycle(tol,1,_LinopF,PrecF,_mmax,_nstep),GridF(_GridF),WsD2F(_WsD2F),WsF2D(_WsF2D)
  {
    Cycle.SetZeroGuess(1);                    // a cycle solves for the correction
  }

  void Name(std::string n){ Cycle.Name(n); }
  void SetZeroGuess(int z){ ZeroGuess=z; }

  // Persistent work fields, as MrhsPGCRNonHermitian's
  std::vector<FieldD> r;
  std::vector<FieldF> rF, eF;
  void EnsureWork(GridBase *grid,int nrhs)
  {
    if ( (int)r.size()==nrhs && r[0].Grid()==grid ) return;
    MrhsPGCRNonHermitian<FieldD>::MakeFields(r,grid,nrhs);
    MrhsPGCRNonHermitian<FieldF>::MakeFields(rF,GridF,nrhs);
    MrhsPGCRNonHermitian<FieldF>::MakeFields(eF,GridF,nrhs);
  }

  // r = src - A psi, returning |r|^2
  RealD Residual(std::vector<FieldD> &src,std::vector<FieldD> &psi)
  {
    GRID_TRACE("MrhsMixedPrecPGCR residual");
    for(int rr=0;rr<(int)src.size();rr++) {
      LinopD.Op(psi[rr],r[rr]);
      axpy(r[rr],-1.0,r[rr],src[rr]);
    }
    return MrhsPGCRNonHermitian<FieldD>::vnorm2(r);
  }
  // psi = psi + sign e, with r as the scratch of the promotion
  void Correct(std::vector<FieldD> &psi,RealD sign)
  {
    for(int rr=0;rr<(int)psi.size();rr++) {
      precisionChange(r[rr],eF[rr],WsF2D);
      axpy(psi[rr],sign,r[rr],psi[rr]);
    }
  }

  void operator()(std::vector<FieldD> &src,std::vector<FieldD> &psi)
  {
    int nrhs=src.size();
    EnsureWork(src[0].Grid(),nrhs);
    steps=0; ResidualUpdates=0; WorstRatio=0.0; Converged=0; Mismatch=0;
    Cycle.steps=0;

    RealD ssq=MrhsPGCRNonHermitian<FieldD>::vnorm2(src);
    RealD rsq=Tolerance*Tolerance*ssq;
    RealD cp=ssq;
    if ( ZeroGuess ) {
      for(int rr=0;rr<nrhs;rr++){ psi[rr]=Zero(); r[rr]=src[rr]; }
    } else {
      cp=Residual(src,psi);
    }

    for(int k=0;k<MaxIterations && cp>rsq;k++){

      for(int rr=0;rr<nrhs;rr++){
        precisionChange(rF[rr],r[rr],WsD2F);
        eF[rr].Checkerboard()=rF[rr].Checkerboard();
      }
      Cycle.FirstCycle=1;
      RealD cpF=Cycle.GCRnStep(rF,eF,rsq);
      steps=Cycle.steps;

      if ( !std::isfinite(cpF) ) { Mismatch=1; break; }   // psi is still the last good iterate

      RealD cp0=cp;
      Correct(psi,1.0);
      cp=Residual(src,psi);
      ResidualUpdates++;
      RealD ratio=std::sqrt(cp/cpF);
      WorstRatio=std::max(WorstRatio,ratio);
      std::cout<<GridLogMessage<<Cycle.name<<" MrhsMixedPrecPGCR("<<Cycle.mmax<<","<<Cycle.nstep<<") "<<steps
               <<" steps cp = "<<cp<<" (cycle "<<cpF<<") target "<<rsq<<std::endl;

      if ( cp<=rsq ) break;
      if ( !(cp<cp0) ) { Correct(psi,-1.0); Mismatch=1; break; }
      if ( ratio>MaxRatio && cp>MinReduction*MinReduction*cp0 ) { Mismatch=1; break; }
    }
    Converged = (cp<=rsq);
    std::cout<<GridLogMessage<<Cycle.name<<" MrhsMixedPrecPGCR: "
             <<(Converged ? "Converged" : Mismatch ? "operator mismatch, stopped" : "did not converge")
             <<" on iteration "<<steps<<" residual updates "<<ResidualUpdates
             <<" residual "<<std::sqrt(cp/ssq)<<" target "<<Tolerance<<std::endl;
  }
};

NAMESPACE_END(Grid);

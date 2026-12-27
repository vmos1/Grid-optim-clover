/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./lib/qcd/action/pseudofermion/OneFlavourSchurCloverRationalActionMP.h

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
#pragma once
// Mixed-precision variant of OneFlavourSchurCloverRationalAction.
//
// Inherits refresh() and S() from the base (run multishift CG in double once
// per trajectory; keeping them full-DP avoids any accept/reject bias).
// Overrides deriv() to use ConjugateGradientMultiShiftMixedPrec for the
// MD force evaluation -- the dominant cost -- or, with md_single_shifts set in the
// OneFlavourSchurRationalExtras, ConjugateGradientMultiShiftSingleShifts, or, with
// HASEN_GRID_STRANGE_MD_DOUBLE=1, ConjugateGradientMultiShift in double.

#include <Grid/qcd/action/pseudofermion/OneFlavourSchurCloverRationalAction.h>
#include <Grid/qcd/action/fermion/WilsonCloverFermion.h>
#include <Grid/qcd/action/fermion/CloverHelpers.h>
#include <Grid/algorithms/iterative/ConjugateGradientMultiShiftMixedPrec.h>
// Fused clover force (opt-in, HASEN_GRID_FUSED_CLOVER_FORCE=1).
#include <Grid/qcd/action/pseudofermion/hasen/fused_clover_force.h>
#include <Grid/qcd/action/pseudofermion/hasen/import_guard.h>

NAMESPACE_BEGIN(Grid);

// Phase timers (HASEN_GRID_STRANGE_TIMERS=1, read once, default OFF): deriv() brackets each
// phase with accelerator_barrier() + usecond() and prints one summary line per call on the
// boss rank. Only the fused clover force path (HASEN_GRID_FUSED_CLOVER_FORCE on) times its pole
// loop and prints the line; with the fused force off, the barriers of the phases before the
// loop still run and nothing is printed. Pure measurement: no field is touched, so numerics are
// unchanged; the barriers serialise the stream, so the sum of phases is slightly above an
// untimed deriv. The switch is
// parsed by ImportSkipEnv (import_guard.h), the strict 0/1 reader of the hasen switches.
inline bool RationalForceTimersEnabled() {
  static const bool on = ImportSkipEnv("HASEN_GRID_STRANGE_TIMERS");
  return on;
}
// Force solver precision (HASEN_GRID_STRANGE_MD_DOUBLE=1, read once, default OFF): deriv() solves
// the force multishift in double precision (ConjugateGradientMultiShift, the base's solver) and
// does not refresh the single-precision operator; the force assembly after the solve is the same
// either way. For fields on which the mixed-precision solver needs far more iterations than the
// double one (rough fields, e.g. the first trajectories from a random start). Off: the
// mixed-precision solver, or the single-shifts one with md_single_shifts. Both switches on is an
// error.
inline bool StrangeMdDoubleEnabled() {
  static const bool on = ImportSkipEnv("HASEN_GRID_STRANGE_MD_DOUBLE");
  return on;
}
struct RationalPhaseClock {
  bool on;
  double t;
  explicit RationalPhaseClock(bool o) : on(o), t(0.0) { mark(); }
  void mark() {
    if (!on) return;
    accelerator_barrier();
    t = usecond();
  }
  // add the time since the last mark/lap to acc (microseconds) and restart the clock
  void lap(double &acc) {
    if (!on) return;
    accelerator_barrier();
    const double n = usecond();
    acc += n - t;
    t = n;
  }
};

template <class ImplD, class ImplF,
          class FermOpD_ = WilsonCloverFermion<ImplD, CloverHelpers<ImplD>>,
          class FermOpF_ = WilsonCloverFermion<ImplF, CloverHelpers<ImplF>>>
class OneFlavourSchurCloverRationalActionMP
    : public OneFlavourSchurCloverRationalAction<ImplD, FermOpD_> {
 public:
  typedef OneFlavourSchurCloverRationalAction<ImplD, FermOpD_> Base;
  typedef typename Base::FermionField FermionField;
  typedef FermOpD_ FermOpD;
  typedef FermOpF_ FermOpF;
  typedef typename ImplD::GaugeField GaugeField;

  // x: separate force degree/tolerance and the refresh-time bounds check (base header); the force
  // multishift below runs on PowerNegHalf, i.e. at x.md_degree and x.md_tolerance.
  OneFlavourSchurCloverRationalActionMP(FermOpD &opD, FermOpF &opF,
                                        GridBase *sp_rbgrid,
                                        OneFlavourRationalParams &p,
                                        int reliable_update_freq = 50,
                                        const OneFlavourSchurRationalExtras &x =
                                            OneFlavourSchurRationalExtras())
      : Base(opD, p, x), opF_(opF), sp_rbgrid_(sp_rbgrid),
        reliable_freq_(reliable_update_freq) {
    if (StrangeMdDoubleEnabled()) {
      if (this->extras.md_single_shifts) {
        std::cout << GridLogError << "OneFlavourSchurCloverRationalActionMP: "
                  << "HASEN_GRID_STRANGE_MD_DOUBLE=1 and md_single_shifts "
                  << "(HASEN_GRID_STRANGE_SINGLE_SHIFTS=1) ask for two different force solvers: "
                  << "set one of them" << std::endl;
        GRID_ASSERT(0);
      }
      std::cout << GridLogMessage << "OneFlavourSchurCloverRationalActionMP: "
                << "HASEN_GRID_STRANGE_MD_DOUBLE=1, force multishift in double precision"
                << std::endl;
    }
  }

  void deriv(const GaugeField &U, GaugeField &dSdU) override {
    auto &FermOp   = this->FermOp;
    auto &PhiOdd   = this->PhiOdd;
    auto &PowerNegHalf = this->PowerNegHalf;
    const int Npole = PowerNegHalf.poles.size();

    std::vector<FermionField> MPhi_k(Npole, FermOp.FermionRedBlackGrid());
    FermionField X(FermOp.FermionRedBlackGrid());
    FermionField Y(FermOp.FermionRedBlackGrid());
    GaugeField tmp(FermOp.GaugeGrid());
    GridBase *fcbgrid = FermOp.FermionRedBlackGrid();

    // Phase timers (microseconds); all clock calls are no-ops with the gate off.
    const bool tm = RationalForceTimersEnabled();
    RationalPhaseClock clk(tm);
    double t_setup = 0, t_solve = 0, t_mpc = 0, t_mpcd = 0, t_mpcdag = 0, t_axpy = 0;
    double t_moo = 0, t_chain = 0, t_mee = 0, t_finish = 0;
    double t_impD = 0, t_prec = 0, t_impF = 0;

    GuardedImportGauge(FermOp, U);
    clk.lap(t_impD);

    SchurDifferentiableOperator<ImplD> Mpc(FermOp);
    if (StrangeMdDoubleEnabled()) {
      // Double-precision force solve: the single-precision operator is not used.
      ConjugateGradientMultiShift<FermionField> msCGd(this->param.MaxIter, PowerNegHalf);
      clk.lap(t_setup);
      msCGd(Mpc, PhiOdd, MPhi_k);
      clk.lap(t_solve);
    } else {
      // Refresh the single-precision operator from the RAW gauge field U.
      // (Not FermOp.Umu, which is the internally-doubled -0.5*U storage and
      // would get re-doubled if fed to opF_.ImportGauge.)
      typename ImplF::GaugeField UmuF(opF_.GaugeGrid());
      // With HASEN_GRID_FAST_LINKS on (the default) one precisionChange with a persistent
      // workspace (hasen/fast_import.h), with =0 the per-direction PeekIndex / precisionChange /
      // PokeIndex.
      HasenGaugeToSingle(UmuF, U);
      clk.lap(t_prec);
      GuardedImportGauge(opF_, UmuF);
      clk.lap(t_impF);

      SchurDifferentiableOperator<ImplF> Mpc_f(opF_);

      if (this->extras.md_single_shifts) {
        // The shift fields in single precision as well; every shift returned at a double-precision
        // true residual at or below the force tolerance, as below.
        ConjugateGradientMultiShiftSingleShifts<FermionField, typename ImplF::FermionField>
            msCG(this->param.MaxIter, PowerNegHalf, sp_rbgrid_, Mpc_f, reliable_freq_);
        msCG.FuseInnerProducts = this->extras.md_fuse_inner_products;
        msCG.FuseShiftUpdates = this->extras.md_fuse_shift_updates;
        msCG.RefineCGTrueResidual = this->extras.md_refine_cg_true_residual;
        clk.lap(t_setup);
        msCG(Mpc, PhiOdd, MPhi_k);
      } else {
        ConjugateGradientMultiShiftMixedPrec<FermionField,
                                             typename ImplF::FermionField>
            msCG(this->param.MaxIter, PowerNegHalf, sp_rbgrid_, Mpc_f, reliable_freq_);
        clk.lap(t_setup);
        msCG(Mpc, PhiOdd, MPhi_k);
      }
      clk.lap(t_solve);
    }

    dSdU = Zero();
    clk.lap(t_axpy);
    if (FusedCloverForceEnabled()) {
      // Fused clover force (HASEN_GRID_FUSED_CLOVER_FORCE=1, hasen/fused_clover_force.h):
      // per pole the hopping derivatives are unchanged; the four
      // MooDeriv/MeeDeriv calls of the loop below become four outer products with the pole's
      // residue a_k (the loop adds each result as dSdU + ak * tmp), accumulated over all poles,
      // and ONE clover pass after the loop (4*Npole calls -> 1).
      FusedCloverForce<ImplD> fused(fcbgrid);
      for (int k = 0; k < Npole; k++) {
        RealD ak = PowerNegHalf.residues[k];
        clk.mark();
        X = MPhi_k[k];
        Mpc.Mpc(X, Y);
        clk.lap(t_mpc);

        Mpc.MpcDeriv(tmp, Y, X);          clk.lap(t_mpcd);
        dSdU = dSdU + ak * tmp;           clk.lap(t_axpy);
        Mpc.MpcDagDeriv(tmp, X, Y);       clk.lap(t_mpcdag);
        dSdU = dSdU + ak * tmp;           clk.lap(t_axpy);
        fused.AccumulateMoo(ak, Y, X);    // FermOp.MooDeriv(Y, X) -> dSdU + ak * tmp
        fused.AccumulateMoo(ak, X, Y);    // FermOp.MooDeriv(X, Y) -> dSdU + ak * tmp
        clk.lap(t_moo);

        FermionField W_e(fcbgrid), Z_e(fcbgrid), tmp1(fcbgrid);
        FermOp.Meooe(X, tmp1);      FermOp.MooeeInv(tmp1, W_e);
        FermOp.MeooeDag(Y, tmp1);   FermOp.MooeeInvDag(tmp1, Z_e);
        clk.lap(t_chain);
        fused.AccumulateMee(ak, Z_e, W_e);  // FermOp.MeeDeriv(Z_e, W_e) -> dSdU + ak * tmp
        fused.AccumulateMee(ak, W_e, Z_e);  // FermOp.MeeDeriv(W_e, Z_e) -> dSdU + ak * tmp
        clk.lap(t_mee);
      }
      clk.mark();
      fused.Finish(FermOp, tmp, "OneFlavourSchurCloverRationalActionMP");
      dSdU = dSdU + tmp;
      clk.lap(t_finish);
      if (tm) TimersReport(U, Npole, t_setup, t_solve, t_mpc, t_mpcd, t_mpcdag, t_axpy,
                                  t_moo, t_chain, t_mee, t_finish, t_impD, t_prec, t_impF,
                                  tmp, Y, X);
      return;
    }
    for (int k = 0; k < Npole; k++) {
      RealD ak = PowerNegHalf.residues[k];
      X = MPhi_k[k];
      Mpc.Mpc(X, Y);

      Mpc.MpcDeriv(tmp, Y, X);          dSdU = dSdU + ak * tmp;
      Mpc.MpcDagDeriv(tmp, X, Y);       dSdU = dSdU + ak * tmp;
      FermOp.MooDeriv(tmp, Y, X, DaggerNo);  dSdU = dSdU + ak * tmp;
      FermOp.MooDeriv(tmp, X, Y, DaggerYes); dSdU = dSdU + ak * tmp;

      FermionField W_e(fcbgrid), Z_e(fcbgrid), tmp1(fcbgrid);
      FermOp.Meooe(X, tmp1);      FermOp.MooeeInv(tmp1, W_e);
      FermOp.MeooeDag(Y, tmp1);   FermOp.MooeeInvDag(tmp1, Z_e);
      FermOp.MeeDeriv(tmp, Z_e, W_e, DaggerNo);  dSdU = dSdU + ak * tmp;
      FermOp.MeeDeriv(tmp, W_e, Z_e, DaggerYes); dSdU = dSdU + ak * tmp;
    }
  }

 private:
  // Print one summary line (seconds, boss rank) for the call just finished, plus a probe of
  // where one MpcDeriv spends its time. The probe re-runs the body of
  // SchurDifferentiableOperator::MpcDeriv (public pieces only) once on the last pole's Y, X, into
  // the scratch field `scr`, with a clock between its steps; it changes no result.
  void TimersReport(const GaugeField &U, int Npole, double t_setup, double t_solve,
                    double t_mpc, double t_mpcd, double t_mpcdag, double t_axpy,
                    double t_moo, double t_chain, double t_mee, double t_finish,
                    double t_impD, double t_prec, double t_impF, GaugeField &scr,
                    const FermionField &Yp, const FermionField &Xp) {
    auto &FermOp = this->FermOp;
    GridBase *fcbgrid = FermOp.FermionRedBlackGrid();
    double p_grid = 0, p_chain = 0, p_hop = 0, p_asm = 0, p_neg = 0;
    RationalPhaseClock pc(true);
    GridRedBlackCartesian *forcecb = new GridRedBlackCartesian(scr.Grid());
    GaugeField ForceO(forcecb);
    GaugeField ForceE(forcecb);
    FermionField tmp1(fcbgrid);
    FermionField tmp2(fcbgrid);
    pc.lap(p_grid);
    const bool input_odd = (Yp.Checkerboard() == Odd);
    FermOp.Meooe(Xp, tmp1);
    FermOp.MooeeInv(tmp1, tmp2);
    pc.lap(p_chain);
    if (input_odd) FermOp.MoeDeriv(ForceO, Yp, tmp2, DaggerNo);
    else           FermOp.MeoDeriv(ForceE, Yp, tmp2, DaggerNo);
    pc.lap(p_hop);
    FermOp.MeooeDag(Yp, tmp1);
    FermOp.MooeeInvDag(tmp1, tmp2);
    pc.lap(p_chain);
    if (input_odd) FermOp.MeoDeriv(ForceE, tmp2, Xp, DaggerNo);
    else           FermOp.MoeDeriv(ForceO, tmp2, Xp, DaggerNo);
    pc.lap(p_hop);
    SchurDifferentiableOperator<ImplD>::AssembleForce(scr, ForceE, ForceO);
    pc.lap(p_asm);
    scr = -scr;
    pc.lap(p_neg);
    delete forcecb;
    if (U.Grid()->IsBoss()) {
      const double s = 1.0e-6;
      const double n = Npole;
      // std::fixed/setprecision are sticky on std::cout: restore them below so the log format of
      // every later line is exactly that of a run with the timers off.
      const std::ios_base::fmtflags f0 = std::cout.flags();
      const std::streamsize p0 = std::cout.precision();
      std::cout << GridLogMessage << std::fixed << std::setprecision(4)
                << "[RationalForceTimers] deriv s: importD " << t_impD * s << " precisionChange "
                << t_prec * s << " importF " << t_impF * s << " setup(rest) " << t_setup * s
                << " solve " << t_solve * s
                << " | " << Npole << " poles: Mpc " << t_mpc * s << " MpcDeriv " << t_mpcd * s
                << " MpcDagDeriv " << t_mpcdag * s << " axpy(2/pole) " << t_axpy * s
                << " Moo(fused,2/pole) " << t_moo * s << " MeeChain " << t_chain * s
                << " Mee(fused,2/pole) " << t_mee * s << " | Finish+add " << t_finish * s
                << " || MpcDeriv+MpcDagDeriv " << (t_mpcd + t_mpcdag) * s << " per-call "
                << (t_mpcd + t_mpcdag) * s / (2.0 * n) << std::endl;
      std::cout << GridLogMessage << std::fixed << std::setprecision(5)
                << "[RationalForceTimers] probe, one MpcDeriv-equivalent s: forcecb+allocs "
                << p_grid * s << " Meooe/MooeeInv chains " << p_chain * s
                << " MoeDeriv+MeoDeriv " << p_hop * s << " AssembleForce " << p_asm * s
                << " negate " << p_neg * s << std::endl;
      std::cout.flags(f0);
      std::cout.precision(p0);
    }
  }

  FermOpF &opF_;
  GridBase *sp_rbgrid_;
  int reliable_freq_;
};

NAMESPACE_END(Grid);

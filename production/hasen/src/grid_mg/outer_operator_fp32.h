#pragma once
// outer_operator_fp32.h
//
// OuterOperatorFP32: the fp32 Schur operator of a rung solve's fp32 outer cycles
// (GRID_MG_OUTER_FP32=1, GridMGSchurSolver::OuterCyclesInFP32). It must be the fp64 operator
// being solved (its gauge field and its mass: the rungs solve at several masses, the multigrid's
// own fp32 operator has only one) or the fp32 cycles solve another problem.
//
// CopyFrom(linop) makes it so at the start of EVERY solver call, from the fp64 operator inside
// the linop the action passed in: the fields Mpc reads are converted to fp32 with
// precisionChange. No gauge field is imported and no import is tracked, so there is nothing to
// go stale: whatever field the action has just imported into its operator (the start of a
// trajectory, a molecular dynamics step, a force-gradient shifted field, the old field after a
// rejection) is the one converted. No communication and no clover inversion: an fp32 import
// would need both.
//
// The target is an existing fp32 operator of the driver at the same mass (LightOpsF), which may
// share its links and clover off-diagonal with other fp32 operators
// (HASEN_GRID_SHARE_OP_FIELDS=1, SharedOperatorFields.h):
//   links          every fp32 import of the gauge field in question leaves exactly the converted
//                  numbers there (the fp32 import is the same rounding of the same links), so
//                  they are compared and normally left alone; if they differ, the whole set is
//                  rewritten and marked as written, and its other users import again;
//   clover term    the diagonal and off-diagonal of the solved parity and the inverse on the other
//                  one are always rewritten. The other half of each is not (Mpc does not read
//                  it), so afterwards this operator holds no complete import: its off-diagonal
//                  set gets a new version that no operator has recorded, which makes the
//                  import-skip tests (SharedFieldsCurrent: import_guard.h,
//                  mixed_cg_rung_solver.h) import again before anyone else uses it.

#include <Grid/Grid.h>

#include <memory>

namespace Grid {

class OuterOperatorFP32 {
 public:
  typedef CompactWilsonCloverFermion<WilsonImplR, CompactCloverHelpers<WilsonImplR>> WCF;
  typedef CompactWilsonCloverFermion<WilsonImplF, CompactCloverHelpers<WilsonImplF>> WCF_f;
  // The base of the SchurDifferentiableOperator the ratio action hands its solvers.
  typedef SchurDiagMooeeOperator<FermionOperator<WilsonImplR>, LatticeFermion> ActionSchurOp;

  OuterOperatorFP32(WCF_f &opF, int cb) : opF_(opF), cb_(cb), schurF_(opF)
  {
    GRID_ASSERT(cb_ == Even || cb_ == Odd);
  }

  LinearOperatorBase<LatticeFermionF> &Linop() { return schurF_; }

  void CopyFrom(LinearOperatorBase<LatticeFermion> &linop)
  {
    GRID_TRACE("OuterOperatorFP32::CopyFrom");
    const double t0 = usecond();
    ActionSchurOp *schur = dynamic_cast<ActionSchurOp *>(&linop);
    WCF *op = schur ? dynamic_cast<WCF *>(&schur->_Mat) : nullptr;
    if (op == nullptr || op->Mass() != opF_.Mass()) {
      std::cout << GridLogError << "OuterOperatorFP32: ";
      if (op == nullptr) std::cout << "the solve is not on a compact clover Schur operator";
      else std::cout << "fp64 operator mass " << op->Mass() << " != fp32 operator mass " << opF_.Mass();
      std::cout << " (GRID_MG_OUTER_FP32)" << std::endl;
      GRID_ASSERT(0);
    }
    if (!wsHalf_)
      wsHalf_.reset(new precisionChangeWorkspace(opF_.FermionRedBlackGrid(), op->FermionRedBlackGrid()));

    if (!SameLinks(opF_.UmuEven, op->UmuEven) || !SameLinks(opF_.UmuOdd, op->UmuOdd)) {
      if (!wsFull_)
        wsFull_.reset(new precisionChangeWorkspace(opF_.GaugeGrid(), op->GaugeGrid()));
      Convert(opF_.Umu, op->Umu, *wsFull_);  // not read by Mpc: the set stays one gauge field
      Convert(opF_.UmuEven, op->UmuEven, *wsHalf_);
      Convert(opF_.UmuOdd, op->UmuOdd, *wsHalf_);
      opF_.MarkLinksWritten(-1);
      ++link_writes_;
    }

    if (cb_ == Odd) {
      Convert(opF_.DiagonalOdd, op->DiagonalOdd, *wsHalf_);
      Convert(opF_.TriangleOdd, op->TriangleOdd, *wsHalf_);
      Convert(opF_.DiagonalInvEven, op->DiagonalInvEven, *wsHalf_);
      Convert(opF_.TriangleInvEven, op->TriangleInvEven, *wsHalf_);
    } else {
      Convert(opF_.DiagonalEven, op->DiagonalEven, *wsHalf_);
      Convert(opF_.TriangleEven, op->TriangleEven, *wsHalf_);
      Convert(opF_.DiagonalInvOdd, op->DiagonalInvOdd, *wsHalf_);
      Convert(opF_.TriangleInvOdd, op->TriangleInvOdd, *wsHalf_);
    }
    opF_.TriangleTag().version = NextSharedFieldVersion();
    opF_.TriangleTag().epoch = -1;
    last_seconds_ = (usecond() - t0) / 1.0e6;
  }

  double LastSeconds() const { return last_seconds_; }   // of the last CopyFrom
  long long LinkWrites() const { return link_writes_; }  // calls that found other links

 private:
  // The old content of out is not wanted: no host copy is brought in for it.
  template <class FieldF, class FieldD>
  static void Convert(FieldF &out, const FieldD &in, const precisionChangeWorkspace &ws)
  {
    out.SetViewMode(AcceleratorWriteDiscard);
    precisionChange(out, in, ws);
  }
  template <class FieldF, class FieldD>
  bool SameLinks(const FieldF &have, const FieldD &want) const
  {
    FieldF d(have.Grid());
    precisionChange(d, want, *wsHalf_);
    d = d - have;
    return norm2(d) == 0.0;
  }

  WCF_f &opF_;
  int cb_;
  SchurDiagMooeeOperator<WCF_f, LatticeFermionF> schurF_;
  std::unique_ptr<precisionChangeWorkspace> wsHalf_, wsFull_;  // made at the first use
  double last_seconds_ = 0.0;
  long long link_writes_ = 0;
};

}  // namespace Grid

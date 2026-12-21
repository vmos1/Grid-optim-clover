/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./lib/qcd/action/fermion/CompactWilsonCloverFermionImplementation.h

    Copyright (C) 2017 - 2022

    Author: paboyle <paboyle@ph.ed.ac.uk>
    Author: Guido Cossu <guido.cossu@ed.ac.uk>
    Author: Daniel Richtmann <daniel.richtmann@gmail.com>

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

#include <Grid/Grid.h>
#include <Grid/qcd/spin/Dirac.h>
#include <Grid/qcd/action/fermion/CompactWilsonCloverFermion.h>


NAMESPACE_BEGIN(Grid);
template<class Impl, class CloverHelpers>
CompactWilsonCloverFermion<Impl, CloverHelpers>::CompactWilsonCloverFermion(GaugeField& _Umu,
                                                                            GridCartesian& Fgrid,
                                                                            GridRedBlackCartesian& Hgrid,
                                                                            const RealD _mass,
                                                                            const RealD _csw_r,
                                                                            const RealD _csw_t,
                                                                            const RealD _cF,
                                                                            const WilsonAnisotropyCoefficients& clover_anisotropy,
                                                                            const ImplParams& impl_p)
  : WilsonBase(_Umu, Fgrid, Hgrid, _mass, impl_p, clover_anisotropy)
  , csw_r(_csw_r)
  , csw_t(_csw_t)
  , cF(_cF)
  , fixedBoundaries(impl_p.boundary_phases[Nd-1] == 0.0)
  , _full(MakeFullStore(&Fgrid, _fullShared))
  , _tri(MakeTriangleStore(&Hgrid, _csw_r, _csw_t, _cF, clover_anisotropy,
                           impl_p.boundary_phases[Nd-1] == 0.0, _triShared))
  , Diagonal(_full->Diagonal),       Triangle(_full->Triangle)
  , DiagonalEven(&Hgrid),            TriangleEven(_tri->TriangleEven)
  , DiagonalOdd(&Hgrid),             TriangleOdd(_tri->TriangleOdd)
  , DiagonalInv(_full->DiagonalInv), TriangleInv(_full->TriangleInv)
  , DiagonalInvEven(&Hgrid), TriangleInvEven(&Hgrid)
  , DiagonalInvOdd(&Hgrid),  TriangleInvOdd(&Hgrid)
  , Tmp(&Fgrid)
  , BoundaryMask(&Fgrid)
  , BoundaryMaskEven(&Hgrid), BoundaryMaskOdd(&Hgrid)
{
  GRID_ASSERT(Nd == 4 && Nc == 3 && Ns == 4 && Impl::Dimension == 3);

  csw_r *= 0.5;
  csw_t *= 0.5;
  if (clover_anisotropy.isAnisotropic)
    csw_r /= clover_anisotropy.xi_0;

  ImportGauge(_Umu);
  if (fixedBoundaries) {
    this->BoundaryMaskEven.Checkerboard() = Even;
    this->BoundaryMaskOdd.Checkerboard() = Odd;
    CompactHelpers::SetupMasks(this->BoundaryMask, this->BoundaryMaskEven, this->BoundaryMaskOdd);
  }
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::Dhop(const FermionField& in, FermionField& out, int dag) {
  WilsonBase::Dhop(in, out, dag);
  if(fixedBoundaries) ApplyBoundaryMask(out);
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::DhopOE(const FermionField& in, FermionField& out, int dag) {
  WilsonBase::DhopOE(in, out, dag);
  if(fixedBoundaries) ApplyBoundaryMask(out);
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::DhopEO(const FermionField& in, FermionField& out, int dag) {
  WilsonBase::DhopEO(in, out, dag);
  if(fixedBoundaries) ApplyBoundaryMask(out);
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::DhopDir(const FermionField& in, FermionField& out, int dir, int disp) {
  WilsonBase::DhopDir(in, out, dir, disp);
  if(this->fixedBoundaries) ApplyBoundaryMask(out);
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::DhopDirAll(const FermionField& in, std::vector<FermionField>& out) {
  WilsonBase::DhopDirAll(in, out);
  if(this->fixedBoundaries) {
    for(auto& o : out) ApplyBoundaryMask(o);
  }
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::M(const FermionField& in, FermionField& out) {
  out.Checkerboard() = in.Checkerboard();
  WilsonBase::Dhop(in, out, DaggerNo); // call base to save applying bc
  Mooee(in, Tmp);
  axpy(out, 1.0, out, Tmp);
  if(fixedBoundaries) ApplyBoundaryMask(out);
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::Mdag(const FermionField& in, FermionField& out) {
  out.Checkerboard() = in.Checkerboard();
  WilsonBase::Dhop(in, out, DaggerYes);  // call base to save applying bc
  MooeeDag(in, Tmp);
  axpy(out, 1.0, out, Tmp);
  if(fixedBoundaries) ApplyBoundaryMask(out);
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::Meooe(const FermionField& in, FermionField& out) {
  WilsonBase::Meooe(in, out);
  if(fixedBoundaries) ApplyBoundaryMask(out);
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::MeooeDag(const FermionField& in, FermionField& out) {
  WilsonBase::MeooeDag(in, out);
  if(fixedBoundaries) ApplyBoundaryMask(out);
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::Mooee(const FermionField& in, FermionField& out) {
  if(in.Grid()->_isCheckerBoarded) {
    if(in.Checkerboard() == Odd) {
      MooeeInternal(in, out, DiagonalOdd, TriangleOdd);
    } else {
      MooeeInternal(in, out, DiagonalEven, TriangleEven);
    }
  } else if(_fullShared) {
    MooeeFullByParity(in, out, false);
  } else {
    MooeeInternal(in, out, Diagonal, Triangle);
  }
  if(fixedBoundaries) ApplyBoundaryMask(out);
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::MooeeDag(const FermionField& in, FermionField& out) {
  Mooee(in, out); // blocks are hermitian
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::MooeeInv(const FermionField& in, FermionField& out) {
  if(in.Grid()->_isCheckerBoarded) {
    if(in.Checkerboard() == Odd) {
      MooeeInternal(in, out, DiagonalInvOdd, TriangleInvOdd);
    } else {
      MooeeInternal(in, out, DiagonalInvEven, TriangleInvEven);
    }
  } else if(_fullShared) {
    MooeeFullByParity(in, out, true);
  } else {
    MooeeInternal(in, out, DiagonalInv, TriangleInv);
  }
  if(fixedBoundaries) ApplyBoundaryMask(out);
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::MooeeInvDag(const FermionField& in, FermionField& out) {
  MooeeInv(in, out); // blocks are hermitian
}

// out = Mooee in - sub. On a checkerboard, without fixed boundaries, one kernel
// (CompactHelpers::MooeeSubKernel); otherwise Mooee followed by the subtraction.
template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::MooeeSub(const FermionField& in, const FermionField& sub, FermionField& out) {
  if(in.Grid()->_isCheckerBoarded && !fixedBoundaries) {
    GRID_ASSERT(in.Checkerboard() == Odd || in.Checkerboard() == Even);
    GRID_ASSERT(sub.Checkerboard() == in.Checkerboard());
    out.Checkerboard() = in.Checkerboard();
    conformable(in, out);
    conformable(in, sub);
    if(in.Checkerboard() == Odd) {
      conformable(in, DiagonalOdd);
      CompactHelpers::MooeeSubKernel(DiagonalOdd.oSites(), 1, in, sub, out, DiagonalOdd, TriangleOdd);
    } else {
      conformable(in, DiagonalEven);
      CompactHelpers::MooeeSubKernel(DiagonalEven.oSites(), 1, in, sub, out, DiagonalEven, TriangleEven);
    }
  } else {
    Mooee(in, out);
    axpy(out, -1.0, sub, out);
  }
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::MooeeDagSub(const FermionField& in, const FermionField& sub, FermionField& out) {
  MooeeSub(in, sub, out); // blocks are hermitian
}

// Mooee - Meooe MooeeInv Meooe. With HopMooeeFused two hopping terms that apply the
// clover term themselves, with the intermediate in tmp; otherwise the four calls.
template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::MpcDiagMooee(const FermionField& in, FermionField& tmp, FermionField& out) {
  if(HopMooeeFused(in)) {
    MooeeInvMeooe(in, tmp, DaggerNo);
    MooeeSubMeooe(in, tmp, out, DaggerNo);
  } else {
    Meooe(in, tmp);
    MooeeInv(tmp, out);
    Meooe(out, tmp);
    MooeeSub(in, tmp, out);
  }
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::MpcDagDiagMooee(const FermionField& in, FermionField& tmp, FermionField& out) {
  if(HopMooeeFused(in)) {
    MooeeInvMeooe(in, tmp, DaggerYes);
    MooeeSubMeooe(in, tmp, out, DaggerYes);
  } else {
    MeooeDag(in, tmp);
    MooeeInvDag(tmp, out);
    MeooeDag(out, tmp);
    MooeeDagSub(in, tmp, out);
  }
}

// The fused kernels hold the arithmetic of the generic hopping kernels with overlapped
// comms and of the device clover kernel, so they stand in for the separate calls only
// where those are what runs: an accelerator build, a checkerboarded field, periodic or
// antiperiodic boundaries. HASEN_GRID_FUSE_HOP_CLOVER=0 keeps the separate calls.
template<class Impl, class CloverHelpers>
bool CompactWilsonCloverFermion<Impl, CloverHelpers>::HopMooeeFused(const FermionField& in) const {
#if (defined(GRID_CUDA) || defined(GRID_HIP)) && defined(GRID_OMP)
  static const bool enabled = [](){ const char *e = getenv("HASEN_GRID_FUSE_HOP_CLOVER"); return !(e && e[0]=='0'); }();
  return enabled
      && in.Grid()->_isCheckerBoarded
      && !fixedBoundaries
      && (WilsonKernelsStatic::Comms == WilsonKernelsStatic::CommsAndCompute)
      && (WilsonKernelsStatic::Opt   == WilsonKernelsStatic::OptGeneric);
#else
  return false;
#endif
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::MooeeInvMeooe(const FermionField& in, FermionField& out, int dag) {
  GRID_ASSERT(HopMooeeFused(in));
  if(in.Checkerboard() == Odd) {
    HopMooeeInternal(CompactHelpers::HopThenMooee, in, in, out, DiagonalInvEven, TriangleInvEven, dag);
  } else {
    HopMooeeInternal(CompactHelpers::HopThenMooee, in, in, out, DiagonalInvOdd, TriangleInvOdd, dag);
  }
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::MooeeSubMeooe(const FermionField& in, const FermionField& x, FermionField& out, int dag) {
  GRID_ASSERT(HopMooeeFused(in));
  GRID_ASSERT(x.Checkerboard() != in.Checkerboard());
  if(in.Checkerboard() == Odd) {
    HopMooeeInternal(CompactHelpers::MooeeMinusHop, x, in, out, DiagonalOdd, TriangleOdd, dag);
  } else {
    HopMooeeInternal(CompactHelpers::MooeeMinusHop, x, in, out, DiagonalEven, TriangleEven, dag);
  }
}

// The sequence of WilsonFermion::DhopInternalOverlappedComms, with the interior kernel
// launched before the comms, and the kernels of CompactWilsonCloverHelpers.
template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::HopMooeeInternal(int                        mode,
                                                                      const FermionField&        hop_in,
                                                                      const FermionField&        site_in,
                                                                      FermionField&              out,
                                                                      const CloverDiagonalField& diagonal,
                                                                      const CloverTriangleField& triangle,
                                                                      int                        dag) {
#if defined(GRID_CUDA) || defined(GRID_HIP)
  GRID_ASSERT((dag == DaggerNo) || (dag == DaggerYes));
  GRID_ASSERT(hop_in.Checkerboard() == Odd || hop_in.Checkerboard() == Even);
  conformable(hop_in.Grid(), this->_cbgrid);
  conformable(hop_in.Grid(), out.Grid());

  // As DhopEO (odd to even) and DhopOE (even to odd)
  const bool from_odd = (hop_in.Checkerboard() == Odd);
  StencilImpl&       st = from_odd ? this->StencilOdd : this->StencilEven;
  DoubledGaugeField& U  = from_odd ? this->UmuEven    : this->UmuOdd;
  out.Checkerboard()    = from_odd ? Even : Odd;
  GRID_ASSERT(diagonal.Checkerboard() == out.Checkerboard());
  GRID_ASSERT(triangle.Checkerboard() == out.Checkerboard());
  if(mode == CompactHelpers::MooeeMinusHop) {
    GRID_ASSERT(site_in.Checkerboard() == out.Checkerboard());
  }

  Compressor compressor(dag);
  const uint64_t Nsite = U.oSites();
  std::vector<std::vector<CommsRequest_t> > requests;
  st.Prepare();
  st.HaloGather(hop_in, compressor);

  // Interior: not waited for
  {
    autoView(U_v,        U,        AcceleratorRead);
    autoView(in_v,       hop_in,   AcceleratorRead);
    autoView(site_v,     site_in,  AcceleratorRead);
    autoView(out_v,      out,      AcceleratorWrite);
    autoView(st_v,       st,       AcceleratorRead);
    autoView(diagonal_v, diagonal, AcceleratorRead);
    autoView(triangle_v, triangle, AcceleratorRead);
    auto buf = st.CommBuf();
    if (dag == DaggerYes) {
      accelerator_forNB(ss, Nsite, Simd::Nsimd(), {
        CompactHelpers::template HopMooeeSiteInt<true>(mode, st_v, U_v, buf, ss, ss, in_v, site_v, out_v, diagonal_v, triangle_v);
      });
    } else {
      accelerator_forNB(ss, Nsite, Simd::Nsimd(), {
        CompactHelpers::template HopMooeeSiteInt<false>(mode, st_v, U_v, buf, ss, ss, in_v, site_v, out_v, diagonal_v, triangle_v);
      });
    }
  }

  st.CommunicateBegin(requests);
  st.CommsMergeSHM(compressor);
  st.CommunicateComplete(requests);
  st.CommsMerge(compressor);

  // Exterior: the sites with a leg off the rank
  {
    autoView(U_v,        U,        AcceleratorRead);
    autoView(in_v,       hop_in,   AcceleratorRead);
    autoView(site_v,     site_in,  AcceleratorRead);
    autoView(out_v,      out,      AcceleratorWrite);
    autoView(st_v,       st,       AcceleratorRead);
    autoView(diagonal_v, diagonal, AcceleratorRead);
    autoView(triangle_v, triangle, AcceleratorRead);
    auto buf = st.CommBuf();
    acceleratorFenceComputeStream();
    const uint64_t sz = st.surface_list.size();
    if (sz > 0) {
      auto ptr = &st.surface_list[0];
      if (dag == DaggerYes) {
        accelerator_forNB(ss, sz, Simd::Nsimd(), {
          int sF = ptr[ss];
          CompactHelpers::template HopMooeeSiteExt<true>(mode, st_v, U_v, buf, sF, sF, in_v, site_v, out_v, diagonal_v, triangle_v);
        });
      } else {
        accelerator_forNB(ss, sz, Simd::Nsimd(), {
          int sF = ptr[ss];
          CompactHelpers::template HopMooeeSiteExt<false>(mode, st_v, U_v, buf, sF, sF, in_v, site_v, out_v, diagonal_v, triangle_v);
        });
      }
    }
    accelerator_barrier();
  }
#else
  GRID_ASSERT(0);
#endif
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::Mdir(const FermionField& in, FermionField& out, int dir, int disp) {
  DhopDir(in, out, dir, disp);
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::MdirAll(const FermionField& in, std::vector<FermionField>& out) {
  DhopDirAll(in, out);
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::MDeriv(GaugeField& force, const FermionField& X, const FermionField& Y, int dag) {
  GRID_ASSERT(!fixedBoundaries); // TODO check for changes required for open bc

  // NOTE: code copied from original clover term
  conformable(X.Grid(), Y.Grid());
  conformable(X.Grid(), force.Grid());
  GaugeField clover_force(force.Grid());
  PropagatorField Lambda(force.Grid());

  // Guido: Here we are hitting some performance issues:
  // need to extract the components of the DoubledGaugeField
  // for each call
  // Possible solution
  // Create a vector object to store them? (cons: wasting space)
  std::vector<GaugeLinkField> U(Nd, this->Umu.Grid());

  Impl::extractLinkField(U, this->Umu);

  force = Zero();
  // Derivative of the Wilson hopping term
  this->DhopDeriv(force, X, Y, dag);

  ///////////////////////////////////////////////////////////
  // Clover term derivative
  ///////////////////////////////////////////////////////////
  Impl::outerProductImpl(Lambda, X, Y);
  //std::cout << "Lambda:" << Lambda << std::endl;

  // The clover-term derivative (WilsonCloverHelpers::CloverDeriv: csw_t on the planes that
  // contain the temporal direction, csw_r on the spatial planes, as in the clover term).
  Helpers::template CloverDeriv<CloverHelpers>(*this, clover_force, U, Lambda, csw_r, csw_t);
  //clover_force *= csw;
  force += clover_force;
}

// Clover-diagonal force on the odd sublattice, the same function as
// WilsonCloverFermion::MooDeriv (WilsonCloverHelpers::CloverDerivCb): the force
// depends only on the gauge links (this->Umu) and the outer product of the
// (odd-parity) fermion fields, not on the stored clover term, so the compact
// Diagonal/Triangle layout plays no part. The factor on each plane is MDeriv's
// (csw_t on the planes that contain the temporal direction, csw_r on the others).
// Open (fixed) temporal boundaries are refused, as in MDeriv: there ImportGauge modifies the
// boundary clover terms (ModifyBoundaries, coefficient cF) and the operator masks the
// boundary, and CloverDerivCb differentiates neither.
template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::MooDeriv(GaugeField& mat, const FermionField& U, const FermionField& V, int dag) {
  GRID_ASSERT(!fixedBoundaries); // open bc: see the note above
  GRID_ASSERT(U.Checkerboard() == Odd);
  GRID_ASSERT(V.Checkerboard() == Odd);
  Helpers::template CloverDerivCb<CloverHelpers>(*this, mat, this->Umu, U, V, csw_r, csw_t);
}

// Clover-diagonal force on the even sublattice: MooDeriv above for even-parity
// inputs (as WilsonCloverFermion::MeeDeriv); open boundaries are refused for the same reason.
template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::MeeDeriv(GaugeField& mat, const FermionField& U, const FermionField& V, int dag) {
  GRID_ASSERT(!fixedBoundaries); // open bc: see the note at MooDeriv
  GRID_ASSERT(U.Checkerboard() == Even);
  GRID_ASSERT(V.Checkerboard() == Even);
  Helpers::template CloverDerivCb<CloverHelpers>(*this, mat, this->Umu, U, V, csw_r, csw_t);
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::MooeeInternal(const FermionField&        in,
                    FermionField&              out,
                    const CloverDiagonalField& diagonal,
                    const CloverTriangleField& triangle) {
  GRID_ASSERT(in.Checkerboard() == Odd || in.Checkerboard() == Even);
  out.Checkerboard() = in.Checkerboard();
  conformable(in, out);
  conformable(in, diagonal);
  conformable(in, triangle);

  CompactHelpers::MooeeKernel(diagonal.oSites(), 1, in, out, diagonal, triangle);
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::MooeeFullByParity(const FermionField& in,
                                                                         FermionField& out, bool inverse) {
  GridBase* hgrid = this->FermionRedBlackGrid();
  FermionField in_e(hgrid), in_o(hgrid), out_e(hgrid), out_o(hgrid);
  pickCheckerboard(Even, in_e, in);
  pickCheckerboard(Odd,  in_o, in);
  if(inverse) {
    MooeeInternal(in_e, out_e, DiagonalInvEven, TriangleInvEven);
    MooeeInternal(in_o, out_o, DiagonalInvOdd,  TriangleInvOdd);
  } else {
    MooeeInternal(in_e, out_e, DiagonalEven, TriangleEven);
    MooeeInternal(in_o, out_o, DiagonalOdd,  TriangleOdd);
  }
  setCheckerboard(out, out_e);
  setCheckerboard(out, out_o);
  out.Checkerboard() = in.Checkerboard();
}

// The full-volume set: own, or (HASEN_GRID_SHARE_OP_FIELDS=1, Impl D or F) one import scratch set
// per Impl and full grid (SharedOperatorFields.h).
template<class Impl, class CloverHelpers>
std::shared_ptr<CompactCloverFullStore<Impl>>
CompactWilsonCloverFermion<Impl, CloverHelpers>::MakeFullStore(GridBase* F, bool& shared) {
  shared = false;
  if constexpr (ShareableWilsonImpl<Impl>::value) {
    if(ShareOpFieldsEnabled()) {
      CompactCloverFullKey k;
      k.F = F;
      shared = true;
      return SharedFieldPool<CompactCloverFullStore<Impl>, CompactCloverFullKey>::Get(
          k, [F] { return new CompactCloverFullStore<Impl>(F); });
    }
  }
  return std::make_shared<CompactCloverFullStore<Impl>>(F);
}

// The off-diagonal halves: own, or shared by operators with the same (shared) link set, csw, cF
// and anisotropy. Standard clover with periodic/antiperiodic time only: the mass must stay out of
// the off-diagonal (SharedOperatorFields.h).
template<class Impl, class CloverHelpers>
std::shared_ptr<CompactCloverTriangleStore<Impl>>
CompactWilsonCloverFermion<Impl, CloverHelpers>::MakeTriangleStore(GridBase* H, RealD k_csw_r, RealD k_csw_t,
                                                                    RealD k_cF,
                                                                    const WilsonAnisotropyCoefficients& anis,
                                                                    bool fixedBC, bool& shared) {
  shared = false;
  if(std::is_same<CloverHelpers, CompactCloverHelpers<Impl>>::value && this->LinksShared() && !fixedBC) {
    CompactCloverTriangleKey k;
    k.links = static_cast<const void*>(this->_links.get());
    k.H = H;
    k.csw_r = k_csw_r;
    k.csw_t = k_csw_t;
    k.cF = k_cF;
    k.aniso = anis.isAnisotropic;
    k.t_direction = anis.t_direction;
    k.xi_0 = anis.xi_0;
    k.nu = anis.nu;
    std::shared_ptr<void> keep = this->_links;
    shared = true;
    return SharedFieldPool<CompactCloverTriangleStore<Impl>, CompactCloverTriangleKey>::Get(
        k, [H, keep] { return new CompactCloverTriangleStore<Impl>(H, keep); });
  }
  return std::make_shared<CompactCloverTriangleStore<Impl>>(H, nullptr);
}

template<class Impl, class CloverHelpers>
void CompactWilsonCloverFermion<Impl, CloverHelpers>::ImportGauge(const GaugeField& _Umu) {
  // NOTE: parts copied from original implementation

  // Import gauge into base class
  double t0 = usecond();
  WilsonBase::ImportGauge(_Umu); // NOTE: called here and in wilson constructor -> performed twice, but can't avoid that

  // Initialize temporary variables
  double t1 = usecond();
  conformable(_Umu.Grid(), this->GaugeGrid());
  GridBase* grid = _Umu.Grid();
  typename Impl::GaugeLinkField Bx(grid), By(grid), Bz(grid), Ex(grid), Ey(grid), Ez(grid);
  CloverField TmpOriginal(grid);
  CloverField TmpInverse(grid);

  // Compute the field strength terms mu>nu
  double t2 = usecond();
  WilsonLoops<Impl>::FieldStrength(Bx, _Umu, Zdir, Ydir);
  WilsonLoops<Impl>::FieldStrength(By, _Umu, Zdir, Xdir);
  WilsonLoops<Impl>::FieldStrength(Bz, _Umu, Ydir, Xdir);
  WilsonLoops<Impl>::FieldStrength(Ex, _Umu, Tdir, Xdir);
  WilsonLoops<Impl>::FieldStrength(Ey, _Umu, Tdir, Ydir);
  WilsonLoops<Impl>::FieldStrength(Ez, _Umu, Tdir, Zdir);

  // Compute the Clover Operator acting on Colour and Spin
  // multiply here by the clover coefficients for the anisotropy
  double t3 = usecond();
  TmpOriginal  = Helpers::fillCloverYZ(Bx) * csw_r;
  TmpOriginal += Helpers::fillCloverXZ(By) * csw_r;
  TmpOriginal += Helpers::fillCloverXY(Bz) * csw_r;
  TmpOriginal += Helpers::fillCloverXT(Ex) * csw_t;
  TmpOriginal += Helpers::fillCloverYT(Ey) * csw_t;
  TmpOriginal += Helpers::fillCloverZT(Ez) * csw_t;

  // Instantiate the clover term
  // - In case of the standard clover the mass term is added
  // - In case of the exponential clover the clover term is exponentiated
  double t4 = usecond();
  CloverHelpers::InstantiateClover(TmpOriginal, TmpInverse, csw_t, this->diag_mass);

  // Convert the data layout of the clover term
  double t5 = usecond();
  CompactHelpers::ConvertLayout(TmpOriginal, Diagonal, Triangle);

  // Modify the clover term at the temporal boundaries in case of open boundary conditions
  double t6 = usecond();
  if(fixedBoundaries) CompactHelpers::ModifyBoundaries(Diagonal, Triangle, csw_t, cF, this->diag_mass);

  // Invert the Clover term
  // In case of the exponential clover with (anti-)periodic boundary conditions exp(-Clover) saved
  // in TmpInverse can be used. In all other cases the clover term has to be explictly inverted.
  // TODO: For now this inversion is explictly done on the CPU
  double t7 = usecond();
  CloverHelpers::InvertClover(TmpInverse, Diagonal, Triangle, DiagonalInv, TriangleInv, fixedBoundaries);

  // Fill the remaining clover fields
  double t8 = usecond();
  pickCheckerboard(Even, DiagonalEven,    Diagonal);
  pickCheckerboard(Even, TriangleEven,    Triangle);
  pickCheckerboard(Odd,  DiagonalOdd,     Diagonal);
  pickCheckerboard(Odd,  TriangleOdd,     Triangle);
  pickCheckerboard(Even, DiagonalInvEven, DiagonalInv);
  pickCheckerboard(Even, TriangleInvEven, TriangleInv);
  pickCheckerboard(Odd,  DiagonalInvOdd,  DiagonalInv);
  pickCheckerboard(Odd,  TriangleInvOdd,  TriangleInv);
  MarkTriangleWritten(-1);  // shared halves: other operators must re-import (SharedOperatorFields.h)

  // Report timings
  double t9 = usecond();

  std::cout << GridLogDebug << "CompactWilsonCloverFermion::ImportGauge timings:" << std::endl;
  std::cout << GridLogDebug << "WilsonFermion::Importgauge = " << (t1 - t0) / 1e6 << std::endl;
  std::cout << GridLogDebug << "allocations =                " << (t2 - t1) / 1e6 << std::endl;
  std::cout << GridLogDebug << "field strength =             " << (t3 - t2) / 1e6 << std::endl;
  std::cout << GridLogDebug << "fill clover =                " << (t4 - t3) / 1e6 << std::endl;
  std::cout << GridLogDebug << "instantiate clover =         " << (t5 - t4) / 1e6 << std::endl;
  std::cout << GridLogDebug << "convert layout =             " << (t6 - t5) / 1e6 << std::endl;
  std::cout << GridLogDebug << "modify boundaries =          " << (t7 - t6) / 1e6 << std::endl;
  std::cout << GridLogDebug << "invert clover =              " << (t8 - t7) / 1e6 << std::endl;
  std::cout << GridLogDebug << "pick cbs =                   " << (t9 - t8) / 1e6 << std::endl;
  std::cout << GridLogDebug << "total =                      " << (t9 - t0) / 1e6 << std::endl;
}

NAMESPACE_END(Grid);

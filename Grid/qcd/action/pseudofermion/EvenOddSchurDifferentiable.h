/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid 

    Source file: ./lib/qcd/action/pseudofermion/EvenOddSchurDifferentiable.h

    Copyright (C) 2015

Author: Peter Boyle <paboyle@ph.ed.ac.uk>
Author: Guido Cossu <guido.cossu@ed.ac.uk>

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
#ifndef QCD_EVEN_ODD_SCHUR_DIFFERENTIABLE_H
#define QCD_EVEN_ODD_SCHUR_DIFFERENTIABLE_H

NAMESPACE_BEGIN(Grid);  

// Base even odd HMC on the normal Mee based schur decomposition.
//
//     M = (Mee Meo) =  (1             0 )   (Mee   0               )  (1 Mee^{-1} Meo)
//         (Moe Moo)    (Moe Mee^-1    1 )   (0   Moo-Moe Mee^-1 Meo)  (0   1         )
//
// Determinant is det of middle factor
// This assumes Mee is indept of U.
//
template<class Impl>
class SchurDifferentiableOperator :  public SchurDiagMooeeOperator<FermionOperator<Impl>,typename Impl::FermionField> 
{
public:
  INHERIT_IMPL_TYPES(Impl);

  typedef FermionOperator<Impl> Matrix;

  SchurDifferentiableOperator (Matrix &Mat) : SchurDiagMooeeOperator<Matrix,FermionField>(Mat) {};

  // Assemble the full force from its half-checkerboard pieces. The host
  // setCheckerboard is a thread_for that forces a host view (and a full
  // device-to-host / host-to-device round trip); the accelerator variant stays
  // on the device. Runtime gate HASEN_GRID_DEVICE_CB=1 (default off).
  static void AssembleForce(GaugeField &Force,const GaugeField &ForceE,const GaugeField &ForceO) {
    static const bool device_cb = [](){ const char *e = getenv("HASEN_GRID_DEVICE_CB"); return e && e[0]=='1'; }();
    if (device_cb) {
      acceleratorSetCheckerboard(Force,ForceE);
      acceleratorSetCheckerboard(Force,ForceO);
    } else {
      setCheckerboard(Force,ForceE);
      setCheckerboard(Force,ForceO);
    }
  }

  // The red-black grid for the half-checkerboard force fields of MpcDeriv and MpcDagDeriv.
  // When the force lives on the operator's gauge grid and the operator's red-black gauge grid
  // is the standard one of that grid (every dimension checkerboarded, as
  // GridRedBlackCartesian(full) makes it), that grid is used and nothing is built. Otherwise
  // one is built from the force's grid for this call and handed back in `built`, which must
  // outlive the fields made on it: an Ls-vectorised operator's gauge grid is not the HMC's,
  // and its red-black grid is not conformable with the HMC force field.
  GridBase *ForceRedBlackGrid(const GaugeField &Force,std::unique_ptr<GridRedBlackCartesian> &built) {
    GridBase *cb = this->_Mat.GaugeRedBlackGrid();
    bool standard = ( Force.Grid() == this->_Mat.GaugeGrid() ) && ( cb != nullptr );
    if ( standard ) {
      standard = ( cb->_ndimension == Force.Grid()->_ndimension ) && ( cb->_checker_dim == 0 );
      for(int d=0; standard && d<cb->_ndimension; d++) standard = ( cb->_checker_dim_mask[d] == 1 );
    }
    if ( standard ) return cb;
    built.reset(new GridRedBlackCartesian(Force.Grid()));
    return built.get();
  }

  void MpcDeriv(GaugeField &Force,const FermionField &U,const FermionField &V) {

    GridBase *fgrid   = this->_Mat.FermionGrid();
    GridBase *fcbgrid = this->_Mat.FermionRedBlackGrid();

    FermionField tmp1(fcbgrid);
    FermionField tmp2(fcbgrid);

    conformable(fcbgrid,U.Grid());
    conformable(fcbgrid,V.Grid());

    // Inputs on either parity for a checkerboarded force (input_odd picks the
    // derivative pieces below). The !CheckerboardedForce() branch takes Odd
    // inputs only: an Even input there would give MoeDeriv/MeoDeriv the wrong parities.
    GRID_ASSERT(U.Checkerboard()==V.Checkerboard());
    const bool input_odd = (U.Checkerboard()==Odd);

    // Forces returned on the full 4D grid (checkerboard including s): same sequence, summed
    if ( !this->_Mat.CheckerboardedForce() ) {
      GRID_ASSERT(U.Checkerboard()==Odd);
      GaugeField ForceO(Force.Grid());
      GaugeField ForceE(Force.Grid());
      this->_Mat.Meooe   (V,tmp1);
      this->_Mat.MooeeInv(tmp1,tmp2);
      this->_Mat.MoeDeriv(ForceO,U,tmp2,DaggerNo);
      this->_Mat.MeooeDag   (U,tmp1);
      this->_Mat.MooeeInvDag(tmp1,tmp2);
      this->_Mat.MeoDeriv(ForceE,tmp2,V,DaggerNo);
      Force = -(ForceO+ForceE);
      return;
    }

    // NOTE Guido: WE DO NOT WANT TO USE THE ucbgrid GRID FOR THE FORCE
    // it is not conformable with the HMC force field
    // Case: Ls vectorised fields
    // INHERIT FROM THE Force field instead
    std::unique_ptr<GridRedBlackCartesian> built;
    GridBase *forcecb = ForceRedBlackGrid(Force,built);
    GaugeField ForceO(forcecb);
    GaugeField ForceE(forcecb);


    //  X^dag Der_oe MeeInv Meo Y      (input on Odd parity)
    //  X^dag Der_eo MooInv Moe Y      (input on Even parity)
    // Use Mooee as nontrivial but gauge field indept
    this->_Mat.Meooe   (V,tmp1);      // input parity -> other parity
    this->_Mat.MooeeInv(tmp1,tmp2);   // diagonal in 'other'
    if (input_odd) this->_Mat.MoeDeriv(ForceO,U,tmp2,DaggerNo);
    else           this->_Mat.MeoDeriv(ForceE,U,tmp2,DaggerNo);
    //  Accumulate the conjugate term
    this->_Mat.MeooeDag   (U,tmp1);
    this->_Mat.MooeeInvDag(tmp1,tmp2);
    if (input_odd) this->_Mat.MeoDeriv(ForceE,tmp2,V,DaggerNo);
    else           this->_Mat.MoeDeriv(ForceO,tmp2,V,DaggerNo);

    GRID_ASSERT(ForceE.Checkerboard()==Even);
    GRID_ASSERT(ForceO.Checkerboard()==Odd);

    AssembleForce(Force,ForceE,ForceO);
    Force=-Force;
  }


  void MpcDagDeriv(GaugeField &Force,const FermionField &U,const FermionField &V) {

    GridBase *fgrid   = this->_Mat.FermionGrid();
    GridBase *fcbgrid = this->_Mat.FermionRedBlackGrid();

    FermionField tmp1(fcbgrid);
    FermionField tmp2(fcbgrid);

    conformable(fcbgrid,U.Grid());
    conformable(fcbgrid,V.Grid());

    // Either parity for a checkerboarded force; the !CheckerboardedForce()
    // branch takes Odd inputs only, as in MpcDeriv.
    GRID_ASSERT(U.Checkerboard()==V.Checkerboard());
    const bool input_odd = (V.Checkerboard()==Odd);

    // Forces returned on the full 4D grid (checkerboard including s): same sequence, summed
    if ( !this->_Mat.CheckerboardedForce() ) {
      GRID_ASSERT(V.Checkerboard()==Odd);
      GaugeField ForceO(Force.Grid());
      GaugeField ForceE(Force.Grid());
      this->_Mat.MeooeDag   (V,tmp1);
      this->_Mat.MooeeInvDag(tmp1,tmp2);
      this->_Mat.MoeDeriv(ForceO,U,tmp2,DaggerYes);
      this->_Mat.Meooe   (U,tmp1);
      this->_Mat.MooeeInv(tmp1,tmp2);
      this->_Mat.MeoDeriv(ForceE,tmp2,V,DaggerYes);
      Force = -(ForceO+ForceE);
      return;
    }

    // NOTE Guido: WE DO NOT WANT TO USE THE ucbgrid GRID FOR THE FORCE
    // it is not conformable with the HMC force field
    // INHERIT FROM THE Force field instead
    std::unique_ptr<GridRedBlackCartesian> built;
    GridBase *forcecb = ForceRedBlackGrid(Force,built);
    GaugeField ForceO(forcecb);
    GaugeField ForceE(forcecb);

    this->_Mat.MeooeDag   (V,tmp1);
    this->_Mat.MooeeInvDag(tmp1,tmp2);
    if (input_odd) this->_Mat.MoeDeriv(ForceO,U,tmp2,DaggerYes);
    else           this->_Mat.MeoDeriv(ForceE,U,tmp2,DaggerYes);

    this->_Mat.Meooe   (U,tmp1);
    this->_Mat.MooeeInv(tmp1,tmp2);
    if (input_odd) this->_Mat.MeoDeriv(ForceE,tmp2,V,DaggerYes);
    else           this->_Mat.MoeDeriv(ForceO,tmp2,V,DaggerYes);

    GRID_ASSERT(ForceE.Checkerboard()==Even);
    GRID_ASSERT(ForceO.Checkerboard()==Odd);

    AssembleForce(Force,ForceE,ForceO);
    Force=-Force;
  }

};

NAMESPACE_END(Grid);

#endif

/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./lib/qcd/action/pseudofermion/hasen/default_on_switch.h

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
// default_on_switch.h: how the 0/1 switches of the hasen headers are read.
// HasenSwitch(name, dflt): unset or empty = dflt; 1 = on; 0 = off; any other value stops the run
// with an error message on Grid's error log stream and a GRID_ASSERT.
// HasenDefaultOnSwitch(name): the five default-on fast paths, HASEN_GRID_PADDED_SMEAR,
// HASEN_GRID_STOUT_SITE_KERNELS, HASEN_GRID_FS_STENCIL, HASEN_GRID_FAST_LINKS,
// HASEN_GRID_FUSED_CLOVER_BUILD: unset, empty or 1 = the fast path; 0 = Grid's stock code for the
// same step (for comparison). The HMC driver reads its HASEN_GRID_MSHIFT_* switches with it too.
// Each caller reads its switch once (function-local static).
#include <Grid/GridCore.h>
#include <cstdlib>
#include <cstring>
#include <iostream>

NAMESPACE_BEGIN(Grid);

// what: the meaning of the two values, for the error message.
inline bool HasenSwitch(const char *name, bool dflt, const char *what)
{
  const char *e = std::getenv(name);
  if (e == nullptr || *e == '\0') return dflt;
  if (std::strcmp(e, "1") == 0) return true;
  if (std::strcmp(e, "0") == 0) return false;
  std::cout << GridLogError << name << "=" << e << ": must be " << what << std::endl;
  const bool switch_value_is_0_or_1 = false;
  GRID_ASSERT(switch_value_is_0_or_1);
  return false;
}

inline bool HasenDefaultOnSwitch(const char *name)
{
  return HasenSwitch(name, true,
                     "0 (Grid's stock code path) or 1 (fast path; unset or empty = 1, the default).");
}

NAMESPACE_END(Grid);

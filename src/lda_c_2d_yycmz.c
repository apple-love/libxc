/*
 Copyright (C) 2006-2007 M.A.L. Marques

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/


#include "util.h"

/************************************************************************
 The two-dimensional homogeneous electron gas with symmetric dual-gate screening: exchange-correlation functional and other ground-state properties, as parametrized by Yang et al.
************************************************************************/

#define XC_LDA_C_2D_YYCMZ  773   /* Yang et al             */

#include "maple2c/lda_exc/lda_c_2d_yycmz.c"
#include "work_lda.c"

#ifdef __cplusplus
extern "C"
#endif
const xc_func_info_type xc_func_info_lda_c_2d_yycmz = {
  XC_LDA_C_2D_YYCMZ,
  XC_CORRELATION,
  "YYCMZ (for 2D systems)",
  XC_FAMILY_LDA,
  {&xc_ref_Yang2025_045136, NULL, NULL, NULL, NULL},
  XC_FLAGS_2D | MAPLE2C_FLAGS,
  1e-9,
  {0, NULL, NULL, NULL, NULL},
  NULL, NULL,
  &work_lda, NULL, NULL
};

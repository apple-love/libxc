/*
 Copyright (C) 2006-2007 M.A.L. Marques

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/


#include "util.h"

/************************************************************************
 Correlation in the two-dimensional homogeneous electron gas with double-gate screened Coulomb potential
 , as parametrized by Yang et al.
************************************************************************/

#define XC_LDA_C_2D_DOUBLEGATESCREENED_YYMZ  768   /* Yang et al             */

typedef struct{
  double dgate; /* knot sequence */
} lda_c_2d_doubleGateScreened_params;

#define N_PAR 1
static const char  *names[N_PAR] = { "dgate" };
static const char  *desc[N_PAR]  = { "distance between 2D HEG and each of the gate" };
static const double doubleGateScreened_values[N_PAR] = { 0 };

static void
doubleGateScreened_set_ext_params(xc_func_type *p, const double *ext_params)
{
  assert(p != NULL);
  lda_c_2d_doubleGateScreened_params * params = (lda_c_2d_doubleGateScreened_params *) p->params;

  const double *ep = (ext_params != NULL) ? ext_params: p->info->ext_params.values;

  /* External parameters */
  params->dgate = *ep;

}

static void
lda_c_2d_doubleGateScreened_init(xc_func_type *p)
{
  assert(p!=NULL && p->params == NULL);
  p->params = libxc_malloc(sizeof(lda_c_2d_doubleGateScreened_params));
}

#include "maple2c/lda_exc/lda_c_2d_doubleGateScreened_yymz.c"
#include "work_lda.c"

#ifdef __cplusplus
extern "C"
#endif
const xc_func_info_type xc_func_info_lda_c_2d_doublegatescreened_yymz = {
  XC_LDA_C_2D_DOUBLEGATESCREENED_YYMZ,
  XC_CORRELATION,
  "YYMZ (for double gate screened 2D systems)",
  XC_FAMILY_LDA,
  {&xc_ref_Yang2025_045136, NULL, NULL, NULL, NULL},
  XC_FLAGS_2D | MAPLE2C_FLAGS,
  1e-9,
  {N_PAR, names, desc, doubleGateScreened_values, doubleGateScreened_set_ext_params},
  lda_c_2d_doubleGateScreened_init, NULL,
  &work_lda, NULL, NULL
};

(*
 Copyright (C) 2017 M.A.L. Marques
               2021 Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*)

(* type: lda_exc *)
(* prefix:
  lda_x_2d_doubleGateScreened_params *params;

  assert(p->params != NULL);
  params = (lda_x_2d_doubleGateScreened_params * )(p->params);
*)

$define xc_dimensions_2d

d := params_a_dgate:

f1 := (Q) -> ( Pi/4/sqrt(2)*Q + 1.328*Q^2 + 2/3*2.79*Q^3 )/( 1 + 2.447*Q + 3.61*Q^2 + 2.79*Q^3 ):

ax := (rs, p) -> -sqrt(2)/Pi/rs*( opz_pow_n(p,3/2)*f1( opz_pow_n(p,1/2)*d/rs) + opz_pow_n(-p,3/2)*f1(opz_pow_n(-p,1/2)*d/rs) ):

f := (rs, p) -> ax(rs, p):

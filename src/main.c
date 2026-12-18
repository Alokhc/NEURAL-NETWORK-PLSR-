#include "mat/mat.h"
#include "rng/rng.h"
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#include <stdio.h>
// #include <stdlibib.h>

float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

void sigmoid_back(Mat z, Mat a, Mat da) {
  for (size_t i = 0; i < z.rows; ++i) {
    for (size_t j = 0; j < z.cols; ++j) {
      float a_ij = a.data[i * a.rowstr + j * a.colstr];
      float da_ij = da.data[i * da.rowstr + j * da.colstr];

      z.data[i * z.rowstr + j * z.colstr] = da_ij * a_ij * (1.0f - a_ij);
    }
  }
}
#define MAT_SIZE 512


#define BEST_OF_N 8
// macro to make the matrises in structurted data
float calc_loose(Mat target, Mat our) {
  for (size_t i = 0; i < target.cols * target.rows; ++i) {
    float squ = target.data[i] - our.data[i];
    finall_loss += (squ * squ);
  }
  float finall_loss = 0.0f;
  return finall_loss;
}
#define MAT_NEW(rows, cols) mat_new((rows), (cols), (float[(rows) * (cols)]){})


float log_loss(Mat a, Mat y) {
  float result = 0.0f;

  for (size_t i = 0; i < a.rows * a.cols; ++i) {
    float ai = a.data[i];
    float yi = y.data[i];
    result += -yi * logf(ai) - (1.0f - yi) * logf(1.0f - ai);
  }

  return result;
}

int main(void) {
  printf("--  xor neural network -- \n");
  // rng_seed(1, 1);
  // this is our traning sata
  // clang-format of

#define layer_0 2
#define layer_1 3
#define layer_2 1

#define batch_len 4
#define bias 1
Mat xs = mat_new(4, 2,
                 (float[]){
                     0,
                     0,
                     0,
                     1,
                     1,
                     0,
                     1,
                     1,
                 });

Mat ys = mat_new(4, 1,
                 (float[]){
                     0,
                     1,
                     1,
                     0,
                 });


    
  // clang-format on

  // matrix init
  Mat a0 = MAT_NEW(batch_len, layer_0 + bias);
  Mat dw0 = MAT_NEW(layer_0 + bias, layer_1);
  Mat ew0 = MAT_NEW(layer_0 + bias, layer_1);
  Mat w0 = MAT_NEW(layer_0 + bias, layer_1);
  Mat z0 = MAT_NEW(batch_len, layer_1);
  Mat dz0 = MAT_NEW(batch_len, layer_1);

  Mat a1 = MAT_NEW(batch_len, layer_1 + bias);
  Mat da1 = MAT_NEW(batch_len, layer_1);
  Mat ew1 = MAT_NEW(layer_1 + bias, layer_2);
  Mat w1 = MAT_NEW(layer_1 + bias, layer_2);
  Mat dw1 = MAT_NEW(layer_1 + bias, layer_2);
  Mat z1 = MAT_NEW(batch_len, layer_2);
  Mat dz1 = MAT_NEW(batch_len, layer_2);

  Mat a2 = MAT_NEW(batch_len, layer_2);
  // setting up the bias neuron
  mat_set(a0, 1.0f);
  mat_set(a1, 1.0f);

  mat_fun(w0, rng_norm);
  mat_fun(w1, rng_norm);

  // setting up the input
  mat_cpy(a0, xs);

  #define EPOCS 4000

  for (int epc = 0; epc < EPOCS; ++epc) {
    // -- forward passing --
    mat_mul(z0, a0, w0);
    mat_app_fun(a1, z0, sigmoid);
    mat_mul(z1, a1, w1);
    mat_app_fun(a2, z1, sigmoid);

    //  -- backdrop --  /
    mat_sub(dz1, a2, ys);
    mat_mul(dw1, mat_tran(a1), dz1);
    w1.rows -= bias;
    mat_mul(da1, dz1, mat_tran(w1));
    sigmoid_back(dz0, a1, da1);
    mat_mul(dw0, mat_tran(a0), dz0);

    w1.rows += bias;

    // calculation the loss
    //
    // wihout propogation
    float loss = calc_loose(a2, ys);

    if (epc % 1000 == 0) {
      printf("the loose is %.3f: \n", loss);
    }
    float epls = 1e-4;
    for (int i = 0; i < w0.rows * w0.cols; ++i) {
      float real_val = w0.data[i];
      w0.data[i] -= epls;

      mat_mul(z0, a0, w0);
      mat_app_fun(a1, z0, sigmoid);
      mat_mul(z1, a1, w1);
      mat_app_fun(a2, z1, sigmoid);

      float pre_fin_loss = log_loss(ys, a2);

      ew0.data[i] = (pre_fin_loss - loss) / epls;

      w0.data[i] = real_val;
    }
    for (int j = 0; j < w1.rows * w1.cols; ++j) {
      float real_w1val = w1.data[j];
      w1.data[j] -= epls;
      mat_mul(z0, a0, w0);
      mat_app_fun(a1, z0, sigmoid);
      mat_mul(z1, a1, w1);
      mat_app_fun(a2, z1, sigmoid);

      float pre_fin_loss = log_loss(ys, a2);

      ew1.data[j] = (pre_fin_loss - loss) / epls;

      w1.data[j] = real_w1val;
    }
    // changing the weight data
    float alpha = 1e-1;
    for (int i = 0; i < w0.rows * w0.cols; i++) {
      w0.data[i] -= alpha * dw0.data[i];
    }
    for (int i = 0; i < w1.rows * w1.cols; i++) {
      w1.data[i] -= alpha * dw1.data[i];
    }
  }
  printf("\n ---- our target ----\n");
  mat_print(ys);
  printf("\n  ------our output   ----\n");
  mat_print(a2);

  return 0;
}

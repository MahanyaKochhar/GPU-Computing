#include<iostream>
using namespace std;
#include<cuda_runtime.h>

__global__ void vector_add(float* a , float* b , float* c, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < N )
    {
        c[i] = a[i] + b[i];
    }
}

const int N = 1000;
const int NO_OF_BLOCKS = (N + 100 - 1) / 100;

int main()
{
    float *a = new float[N];
    float *b = new float[N];
    float *c = new float[N];

    for(int i = 0 ; i < N ; i++)
    {
        a[i] = i;
        b[i] = i + 1;
    }

    float *a_d;
    float *b_d;
    float *c_d;
    cudaMalloc(&a_d,N * sizeof(float));
    cudaMalloc(&b_d,N * sizeof(float));
    cudaMalloc(&c_d, N * sizeof(float));
    cudaMemcpy(a_d,a,N * sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(b_d,b,N * sizeof(float),cudaMemcpyHostToDevice);
    vector_add<<<NO_OF_BLOCKS, 100>>>(a_d, b_d, c_d, N);
    cudaDeviceSynchronize();
    cudaMemcpy(c,c_d,N * sizeof(float),cudaMemcpyDeviceToHost);
    cudaFree(a_d);
    cudaFree(b_d);
    cudaFree(c_d);
    for(int i = 0 ; i < N ; i++)
    {
        cout << c[i] << " ";
    }
    delete[] a;
    delete[] b;
    delete[] c;
}
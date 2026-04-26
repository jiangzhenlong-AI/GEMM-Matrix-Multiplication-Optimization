#include<iostream>
#include<cmath>
#include<vector>
#include<chrono>
#include <omp.h>
#include <cstring>


// 统一管理可配置参数
#define BLOCK 128
// 可配置的测试矩阵尺寸（方便切换1024/2048）
#define TEST_M 2048
#define TEST_N 2048
#define TEST_K 2048

// 优化0：基础版i-j-k三重循环
// 核心问题：B矩阵跨步访问，破坏空间局部性，缓存命中率极低
void gemm_baseline(const float* A, const float* B, float* C, int M, int N, int K) {
	//原始三重循环直接计算出Cij的值
	for (int i = 0; i < M; i++)
	{
		for (int j = 0; j < N; j++)
		{
			float t = 0;
			for (int k = 0; k < K; k++)
			{
				//随着k的每次增加，读取B矩阵的内存并非连续，而是跳跃，无法触发硬件预取
				t += A[i * K + k] * B[k * N + j];
			}
			C[i * N + j] = t;
		}
	}
	return;
}

// 优化1：循环重排i-k-j
// 核心优化：调整循环顺序，实现B/C矩阵连续内存访问，提升空间局部性
void gemm_ikj(const float* A, const float* B, float* C, int M, int N, int K) {
	//调整计算顺序，从i-j-k调为i-k-j，计算Cij的部分，但算到最后加起来与答案相同，相当于调整了计算的顺序。
	for (int i = 0; i < M; i++)
	{
		for (int k = 0; k < K; k++)
		{
			float a = A[i * K + k];
			for (int j = 0; j < N; j++)
			{
				//调整计算顺序后，最内层循环为j，随着j的每次改变读取B的内存和读取C的内存都为相邻内存
				//便不需要最内层每次循环都要去再读一次内存，提高了速率
				//因为是把算的数据加到C矩阵里，所以需要将C初始化为全零
				C[i * N + j] += a * B[N * k + j];
			}
		}
	}
	return;
}

// 优化2：分块阻塞Tiling
// 核心优化：将大矩阵分块，适配CPU缓存，解决容量不命中，提升时间局部性

void gemm_tiling(const float* A, const float* B, float* C, int M, int N, int K) {
	//将矩阵分为block*block大小的块
	for (int k_block = 0; k_block < K; k_block += BLOCK)
	{
		for (int i_block = 0; i_block < M; i_block += BLOCK)
		{
			for (int j_block = 0; j_block < N; j_block += BLOCK)
			{
				int iend = i_block + BLOCK;
				int jend = j_block + BLOCK;
				int kend = k_block + BLOCK;
				//边界检查
				if (iend > M) iend = M;
				if (jend > N) jend = N;
				if (kend > K) kend = K;
				//每次只读一个块大小的数据进入缓存，计算也只涉及到这块里面的数据
				//不会出现读取后面数据进入缓存然后把前面进来但还要用的数据给挤出缓存的情况
				for (int i = i_block; i < iend; i++)
				{
					for (int k = k_block; k < kend; k++)
					{
						float a = A[i * K + k];
						for (int j = j_block; j < jend; j++)
						{
							//因为是把算的数据加到C矩阵里，所以需要将C初始化为全零
							C[i * N + j] += a * B[k * N + j];
						}
					}
				}
			}
		}
	}
}

// 优化3：OpenMP多核并行
// 核心优化：对i_block行块并行，无数据竞争，无锁高效，自动线程汇合
void gemm_openmp(const float* A, const float* B, float* C, int M, int N, int K) {
	for (int k_block = 0; k_block < K; k_block += BLOCK)
	{
//启动openmp，将下面的for循环内容分别交给不同的线程，也就是将不同行的计算交给不同的线程计算，且这样不会出现同时写同一个C中的元素
#pragma omp parallel for
		for (int i_block = 0; i_block < M; i_block += BLOCK)
		{
			for (int j_block = 0; j_block < N; j_block += BLOCK)
			{
				int iend = i_block + BLOCK;
				int jend = j_block + BLOCK;
				int kend = k_block + BLOCK;
				if (iend > M) iend = M;
				if (jend > N) jend = N;
				if (kend > K) kend = K;
				for (int i = i_block; i < iend; i++)
				{
					for (int k = k_block; k < kend; k++)
					{
						float a = A[i * K + k];
						for (int j = j_block; j < jend; j++)
						{
							C[i * N + j] += a * B[k * N + j];
						}
					}
				}
			}
		}
	}
}

// 功能正确性验证：小矩阵测试，确保结果正确
bool verify_correctness() {
	const int M = 3, N = 3, K = 3;
	// 构造小矩阵
	std::vector<float> A = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
	std::vector<float> B = { 9, 8, 7, 6, 5, 4, 3, 2, 1 };
	std::vector<float> C(M * N, 0.0f);
	// 手动计算的正确结果
	std::vector<float> correct_C = { 30, 24, 18, 84, 69, 54, 138, 114, 90 };

	// 用优化后的版本测试（以ikj为例）
	gemm_ikj(A.data(), B.data(), C.data(), M, N, K);

	// 对比结果
	const float eps = 1e-6f;
	for (int i = 0; i < M * N; i++) {
		if (fabs(C[i] - correct_C[i]) > eps) {
			std::cerr << "正确性验证失败：C[" << i << "] = " << C[i]<< ", 正确值 = " << correct_C[i] << std::endl;
			return false;
		}
	}
	std::cout << "功能正确性验证通过" << std::endl << std::endl;
	return true;
}

// 主函数：功能验证+性能测试
int main() {

	//功能正确性验证
	if (!verify_correctness()) {
		return -1;
	}

	// 矩阵尺寸定义
	const int M = TEST_M, N = TEST_N, K = TEST_K;
	// 内存申请、矩阵初始化（A/B全1，C全0，用于累加计算）
	std::vector<float> A(M * K, 1.0f);
	std::vector<float> B(K * N, 1.0f);
	std::vector<float> C(M * N, 0.0f);

	// GEMM浮点运算总量公式：2*M*N*K
	double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);

	// 依次调用4个版本的函数，输出耗时、GFLOPS
	//优化0输出
	auto start = std::chrono::high_resolution_clock::now();
	gemm_baseline(A.data(), B.data(), C.data(), M, N, K);
	auto end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> duration = end - start;
	double gflops = flops / duration.count() / 1e9;
	std::cout << "-------------原始方案（优化0）------------\n";
	std::cout << "矩阵规模：" << M << "x" << K << " * " << K << "x" << N << std::endl;
	std::cout << "计算耗时：" << duration.count() << "秒" << std::endl;
	std::cout << "计算性能：" << gflops << std::endl;


	//优化1输出
	std::memset(C.data(), 0, C.size() * sizeof(float));
	start = std::chrono::high_resolution_clock::now();
	gemm_ikj(A.data(), B.data(), C.data(), M, N, K);
	end = std::chrono::high_resolution_clock::now();
	duration = end - start;
	gflops = flops / duration.count() / 1e9;
	std::cout << "-------------循环重排方案（优化1）------------\n";
	std::cout << "矩阵规模：" << M << "x" << K << " * " << K << "x" << N << std::endl;
	std::cout << "计算耗时：" << duration.count() << "秒" << std::endl;
	std::cout << "计算性能：" << gflops << std::endl;

	//优化2输出
	std::memset(C.data(), 0, C.size() * sizeof(float));
	start = std::chrono::high_resolution_clock::now();
	gemm_tiling(A.data(), B.data(), C.data(), M, N, K);
	end = std::chrono::high_resolution_clock::now();
	duration = end - start;
	gflops = flops / duration.count() / 1e9;
	std::cout << "-------------分块阻塞方案（优化2）------------\n";
	std::cout << "矩阵规模：" << M << "x" << K << " * " << K << "x" << N << std::endl;
	std::cout << "计算耗时：" << duration.count() << "秒" << std::endl;
	std::cout << "计算性能：" << gflops << std::endl;

	//优化3输出
	std::memset(C.data(), 0, C.size() * sizeof(float));
	start = std::chrono::high_resolution_clock::now();
	gemm_openmp(A.data(), B.data(), C.data(), M, N, K);
	end = std::chrono::high_resolution_clock::now();
	duration = end - start;
	gflops = flops / duration.count() / 1e9;
	std::cout << "-------------多核并行方案（优化3）------------\n";
	std::cout << "矩阵规模：" << M << "x" << K << " * " << K << "x" << N << std::endl;
	std::cout << "计算耗时：" << duration.count() << "秒" << std::endl;
	std::cout << "计算性能：" << gflops << std::endl;

	return 0;
}
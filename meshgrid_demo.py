import torch
import numpy as np

print("=== torch.meshgrid 완전 이해하기 ===\n")

# 1. 간단한 예시로 시작
print("=== 1. 기본 개념 ===")
output_idx = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])  # 8개 출력 채널
input_idx = torch.tensor([0, 1, 2])                   # 3개 입력 채널

print(f"output_idx: {output_idx.tolist()}")
print(f"input_idx: {input_idx.tolist()}")

# 2. meshgrid 실행
mesh_output, mesh_input = torch.meshgrid([output_idx, input_idx], indexing='ij')

print(f"\n=== 2. meshgrid 결과 ===")
print(f"mesh_output.shape: {mesh_output.shape}")
print(f"mesh_input.shape: {mesh_input.shape}")

print(f"\nmesh_output:")
print(mesh_output)
print(f"\nmesh_input:")
print(mesh_input)

# 3. 실제 Conv weight로 테스트
print(f"\n=== 3. 실제 Conv weight 테스트 ===")
# 가짜 conv1.weight 생성 [16, 3, 3, 3]
conv_weight = torch.randn(16, 3, 3, 3)
print(f"원본 conv_weight.shape: {conv_weight.shape}")

# 각 채널에 고유한 값 넣어서 추적하기 쉽게 만들기
for i in range(16):
    conv_weight[i, :, :, :] = i * 100  # 채널 0은 0, 채널 1은 100, 채널 2는 200...

print(f"원본 conv_weight[0, 0, 0, 0]: {conv_weight[0, 0, 0, 0]}")  # 0
print(f"원본 conv_weight[1, 0, 0, 0]: {conv_weight[1, 0, 0, 0]}")  # 100
print(f"원본 conv_weight[7, 2, 0, 0]: {conv_weight[7, 2, 0, 0]}")  # 700

# 4. meshgrid로 부분 추출
print(f"\n=== 4. meshgrid로 부분 추출 ===")
extracted_weight = conv_weight[mesh_output, mesh_input]
print(f"추출된 weight.shape: {extracted_weight.shape}")

# 5. 결과 확인
print(f"\n=== 5. 추출 결과 확인 ===")
print(f"추출된 weight[0, 0, 0, 0]: {extracted_weight[0, 0, 0, 0]}")  # 채널 0의 값
print(f"추출된 weight[1, 0, 0, 0]: {extracted_weight[1, 0, 0, 0]}")  # 채널 1의 값
print(f"추출된 weight[7, 2, 0, 0]: {extracted_weight[7, 2, 0, 0]}")  # 채널 7의 값

# 6. 직접 인덱싱과 비교
print(f"\n=== 6. 직접 인덱싱과 비교 ===")
direct_weight = conv_weight[output_idx][:, input_idx]
print(f"직접 인덱싱 결과.shape: {direct_weight.shape}")
print(f"결과가 같은가? {torch.equal(extracted_weight, direct_weight)}")

# 7. 단계별 이해
print(f"\n=== 7. 단계별 이해 ===")
print("meshgrid가 하는 일:")
print("1. output_idx [0,1,2,3,4,5,6,7]를 각 input_idx마다 반복")
print("2. input_idx [0,1,2]를 각 output_idx마다 반복")
print()

print("mesh_output의 의미:")
for i in range(8):
    print(f"  행 {i}: {mesh_output[i].tolist()} → 출력채널 {i}가 모든 입력채널과 연결")

print("\nmesh_input의 의미:")
for i in range(8):
    print(f"  행 {i}: {mesh_input[i].tolist()} → 입력채널 [0,1,2]와 연결")

# 8. 실제 추출 과정 시뮬레이션
print(f"\n=== 8. 실제 추출 과정 시뮬레이션 ===")
print("conv_weight[mesh_output, mesh_input]가 하는 일:")
print()

manual_result = torch.zeros(8, 3, 3, 3)
for out_idx in range(8):
    for in_idx in range(3):
        # mesh_output[out_idx, in_idx] = out_idx (출력 채널)
        # mesh_input[out_idx, in_idx] = in_idx (입력 채널)
        original_out = mesh_output[out_idx, in_idx].item()
        original_in = mesh_input[out_idx, in_idx].item()
        
        manual_result[out_idx, in_idx] = conv_weight[original_out, original_in]
        
        if out_idx < 3 and in_idx < 3:  # 처음 몇 개만 출력
            print(f"결과[{out_idx},{in_idx}] = 원본[{original_out},{original_in}] = {conv_weight[original_out, original_in, 0, 0]}")

print(f"\n수동 계산과 meshgrid 결과가 같은가? {torch.equal(manual_result, extracted_weight)}")

print(f"\n=== 핵심 정리 ===")
print("1. meshgrid는 모든 (출력채널, 입력채널) 조합을 만듦")
print("2. conv_weight[mesh_output, mesh_input]는 해당 조합들을 한번에 추출")
print("3. 결과: [선택된 출력채널 수, 선택된 입력채널 수, 3, 3]")
print("4. 이렇게 해서 원본 [16,3,3,3]에서 [8,3,3,3]을 깔끔하게 추출!") 
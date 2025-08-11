import torch
import numpy as np

print("=== mesh_output vs output_idx 완전 이해하기 ===\n")

# 1. 기본 설정
print("=== 1. 기본 설정 ===")
output_idx = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])  # 8개 출력 채널 선택
input_idx = torch.tensor([0, 1, 2])                   # 3개 입력 채널 선택

print(f"output_idx: {output_idx.tolist()}")
print(f"output_idx.shape: {output_idx.shape}")
print(f"input_idx: {input_idx.tolist()}")
print(f"input_idx.shape: {input_idx.shape}")

# 2. meshgrid 실행
mesh_output, mesh_input = torch.meshgrid([output_idx, input_idx], indexing='ij')

print(f"\n=== 2. meshgrid 실행 후 ===")
print(f"mesh_output.shape: {mesh_output.shape}")
print(f"mesh_input.shape: {mesh_input.shape}")

print(f"\n📌 핵심 차이점:")
print(f"output_idx는 1차원: {output_idx.shape}")
print(f"mesh_output은 2차원: {mesh_output.shape}")
print()

# 3. 실제 값 비교
print("=== 3. 실제 값 비교 ===")
print("output_idx:")
print(f"  {output_idx}")
print()
print("mesh_output:")
print(f"  {mesh_output}")
print()

# 4. 각각의 의미
print("=== 4. 각각의 의미 ===")
print("🔸 output_idx의 의미:")
print("  - '선택할 출력 채널 번호들의 리스트'")
print("  - [0, 1, 2, 3, 4, 5, 6, 7] = '0번부터 7번까지 출력채널 선택'")
print()

print("🔸 mesh_output의 의미:")
print("  - '실제 인덱싱할 때 사용할 2D 매트릭스'")
print("  - 각 행은 하나의 출력채널이 모든 입력채널과 연결되는 패턴")
print()

# 5. 실제 Conv weight로 테스트
print("=== 5. 실제 Conv weight 테스트 ===")
# 원본 conv weight [16, 3, 3, 3] 생성
conv_weight = torch.zeros(16, 3, 3, 3)

# 각 채널에 고유 값 설정 (추적하기 쉽게)
for out_ch in range(16):
    for in_ch in range(3):
        conv_weight[out_ch, in_ch, :, :] = out_ch * 100 + in_ch * 10

print(f"원본 conv_weight.shape: {conv_weight.shape}")
print()
print("원본 conv_weight의 일부 값들:")
for out_ch in range(5):  # 처음 5개 출력채널만
    for in_ch in range(3):
        val = conv_weight[out_ch, in_ch, 0, 0].item()
        print(f"  conv_weight[{out_ch}, {in_ch}, 0, 0] = {val}")

# 6. 두 가지 방법으로 추출해보기
print(f"\n=== 6. 두 가지 방법으로 추출 ===")

# 방법 1: output_idx만 사용 (직접 인덱싱)
print("🔸 방법 1: output_idx로 직접 인덱싱")
direct_result = conv_weight[output_idx]  # [8, 3, 3, 3]
print(f"conv_weight[output_idx].shape: {direct_result.shape}")
print("결과의 일부 값들:")
for i in range(3):  # 처음 3개만
    for j in range(3):
        val = direct_result[i, j, 0, 0].item()
        print(f"  결과[{i}, {j}, 0, 0] = {val}")

# 방법 2: meshgrid 사용
print(f"\n🔸 방법 2: meshgrid로 인덱싱")
mesh_result = conv_weight[mesh_output, mesh_input]  # [8, 3, 3, 3]
print(f"conv_weight[mesh_output, mesh_input].shape: {mesh_result.shape}")
print("결과의 일부 값들:")
for i in range(3):  # 처음 3개만
    for j in range(3):
        val = mesh_result[i, j, 0, 0].item()
        print(f"  결과[{i}, {j}, 0, 0] = {val}")

# 7. 두 방법이 같은지 확인
print(f"\n=== 7. 두 방법 결과 비교 ===")
are_equal = torch.equal(direct_result, mesh_result)
print(f"두 방법의 결과가 같은가? {are_equal}")

# 8. 왜 meshgrid를 사용하는가?
print(f"\n=== 8. 왜 meshgrid를 사용하는가? ===")
print("🔸 직접 인덱싱 (output_idx만 사용):")
print("  - conv_weight[output_idx] → [8, 3, 3, 3]")
print("  - 간단하지만, 입력 채널도 선택하고 싶을 때 복잡해짐")
print()

print("🔸 meshgrid 사용:")
print("  - conv_weight[mesh_output, mesh_input] → [8, 3, 3, 3]")  
print("  - 출력 채널과 입력 채널을 독립적으로 선택 가능")
print("  - 더 복잡한 인덱싱 패턴에도 대응 가능")
print()

# 9. 입력 채널도 선택하는 경우 비교
print("=== 9. 입력 채널도 선택하는 경우 ===")
selected_input_idx = torch.tensor([0, 2])  # 입력 채널 0, 2만 선택

print(f"선택할 입력 채널: {selected_input_idx.tolist()}")

# 직접 인덱싱 방법
direct_partial = conv_weight[output_idx][:, selected_input_idx]
print(f"직접 인덱싱: conv_weight[output_idx][:, selected_input_idx].shape = {direct_partial.shape}")

# meshgrid 방법
mesh_out_partial, mesh_in_partial = torch.meshgrid([output_idx, selected_input_idx], indexing='ij')
mesh_partial = conv_weight[mesh_out_partial, mesh_in_partial]
print(f"meshgrid: conv_weight[mesh_out, mesh_in].shape = {mesh_partial.shape}")

print(f"두 방법 결과가 같은가? {torch.equal(direct_partial, mesh_partial)}")

print(f"\n=== 🎯 핵심 정리 ===")
print("1. output_idx: '선택할 채널 번호들' - 1차원 리스트")
print("2. mesh_output: '실제 인덱싱용 2D 매트릭스' - 2차원 배열")
print("3. meshgrid는 모든 (출력, 입력) 조합을 자동으로 생성")
print("4. 단순한 경우엔 직접 인덱싱도 가능하지만, 복잡한 선택엔 meshgrid가 유용")
print("5. FedRolex에서는 일관된 방식으로 meshgrid를 사용") 
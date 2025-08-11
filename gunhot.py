import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import OrderedDict
import copy

print("=== FedRolex 스타일 ResNet20 모델 분할 데모 ===\n")

# ResNet20 모델 정의
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet_cifar(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNet_cifar, self).__init__()
        self.in_planes = 16

        self.conv1  = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1    = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        self.linear = nn.Linear(64*block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, 8)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

def ResNet20(num_classes=100):
    depth = 20
    n = (depth - 2) // 6
    return ResNet_cifar(BasicBlock, [n,n,n], num_classes)

# FedRolex 스타일 모델 분할기
class ModelSplitter:
    def __init__(self, global_model, model_rates):
        self.global_model = global_model
        self.global_parameters = global_model.state_dict()
        self.model_rates = model_rates  # [1.0, 0.5, 0.25] 등
        self.rounds = 0
        
    def split_model(self, user_idx, model_rates):
        """FedRolex의 split_model 함수를 단순화한 버전"""
        idx_i = [None for _ in range(len(user_idx))]
        idx = [OrderedDict() for _ in range(len(user_idx))]
        
        for k, v in self.global_parameters.items():
            parameter_type = k.split('.')[-1]
            
            for m in range(len(user_idx)):
                if 'weight' in parameter_type or 'bias' in parameter_type:
                    if parameter_type == 'weight':
                        if v.dim() > 1:  # Conv 레이어
                            input_size = v.size(1)
                            output_size = v.size(0)
                            
                            if 'conv' in k:  # Conv 레이어들
                                if idx_i[m] is None:
                                    idx_i[m] = torch.arange(input_size, device=v.device)
                                
                                input_idx_i_m = idx_i[m]
                                scaler_rate = model_rates[m]  # 각 클라이언트의 모델 비율
                                local_output_size = int(np.ceil(output_size * scaler_rate))
                                
                                # 🔪 핵심: 순환 분할
                                roll = self.rounds % output_size
                                model_idx = torch.arange(output_size, device=v.device)
                                model_idx = torch.roll(model_idx, roll, -1)
                                output_idx_i_m = model_idx[:local_output_size]
                                idx_i[m] = output_idx_i_m
                                
                                idx[m][k] = (output_idx_i_m, input_idx_i_m)
                                
                            elif 'linear' in k:  # Linear 레이어
                                input_idx_i_m = idx_i[m]
                                output_idx_i_m = torch.arange(output_size, device=v.device)
                                idx[m][k] = (output_idx_i_m, input_idx_i_m)
                                
                        else:  # 1D weight (bias 등)
                            if 'linear' in k:
                                input_idx_i_m = torch.arange(v.size(0), device=v.device)
                            else:
                                input_idx_i_m = idx_i[m] if idx_i[m] is not None else torch.arange(v.size(0))
                            idx[m][k] = input_idx_i_m
                            
                    else:  # bias
                        if 'linear' in k:
                            input_idx_i_m = torch.arange(v.size(0), device=v.device)
                        else:
                            input_idx_i_m = idx_i[m] if idx_i[m] is not None else torch.arange(v.size(0))
                        idx[m][k] = input_idx_i_m
                        
        return idx
    
    def distribute(self, user_idx, model_rates):
        """FedRolex의 distribute 함수를 단순화한 버전"""
        param_idx = self.split_model(user_idx, model_rates)
        local_parameters = [OrderedDict() for _ in range(len(user_idx))]
        
        for k, v in self.global_parameters.items():
            parameter_type = k.split('.')[-1]
            
            for m in range(len(user_idx)):
                if 'weight' in parameter_type or 'bias' in parameter_type:
                    if 'weight' in parameter_type:
                        if v.dim() > 1:  # 2D weight
                            # 🔪 핵심: torch.meshgrid로 부분 파라미터 추출
                            if k in param_idx[m] and isinstance(param_idx[m][k], tuple):
                                mesh_indices = torch.meshgrid(param_idx[m][k], indexing='ij')
                                local_parameters[m][k] = copy.deepcopy(v[mesh_indices])
                            else:
                                local_parameters[m][k] = copy.deepcopy(v)
                        else:  # 1D weight
                            if k in param_idx[m]:
                                local_parameters[m][k] = copy.deepcopy(v[param_idx[m][k]])
                            else:
                                local_parameters[m][k] = copy.deepcopy(v)
                    else:  # bias
                        if k in param_idx[m]:
                            local_parameters[m][k] = copy.deepcopy(v[param_idx[m][k]])
                        else:
                            local_parameters[m][k] = copy.deepcopy(v)
                else:
                    # BatchNorm running stats 등
                    local_parameters[m][k] = copy.deepcopy(v)
                    
        return local_parameters, param_idx

# 데모 실행
def main():
    # 1. 전역 모델 생성
    print("=== 1. 전역 모델 생성 ===")
    global_model = ResNet20(100)
    total_params = sum(p.numel() for p in global_model.parameters())
    print(f"전체 모델 파라미터 수: {total_params:,}")
    
    # 2. 모델 구조 확인
    print(f"\n=== 2. 모델 구조 확인 ===")
    for name, param in global_model.named_parameters():
        if 'conv1.weight' in name:  # conv1.weight만 출력
            print(f"{name}: {param.shape}")
    
    # 3. 모델 분할기 생성
    print(f"\n=== 3. Rolling 메커니즘 시연 ===")
    splitter = ModelSplitter(global_model, [1.0, 0.5, 0.25])
    
    # 4. 여러 라운드에 걸친 분할 시뮬레이션 (Rolling 집중)
    user_idx = [1]  # 50% 모델 클라이언트만 테스트
    model_rates = [0.5]  # 50% 모델
    
    print("🎯 50% 모델 클라이언트의 Rolling 패턴 추적:")
    print("conv1.weight [16, 3, 3, 3] → [8, 3, 3, 3] 변화 과정\n")
    
    for round_num in range(8):  # 8라운드로 늘려서 패턴 확인
        print(f"🔄 라운드 {round_num}")
        splitter.rounds = round_num
        
        # Rolling 계산 과정 보여주기
        conv1_weight = global_model.state_dict()['conv1.weight']
        output_size = conv1_weight.size(0)  # 동적으로 출력 채널 수 가져오기
        roll = round_num % output_size
        model_idx = torch.arange(output_size)
        rolled_idx = torch.roll(model_idx, roll, -1)
        local_output_size = int(np.ceil(output_size * 0.5))  # 8개 선택
        selected_channels = rolled_idx[:local_output_size]
        
        print(f"  conv1 출력 채널 수: {output_size}")
        print(f"  roll = {round_num} % {output_size} = {roll}")
        print(f"  원본 인덱스: {model_idx.tolist()}")
        print(f"  rolling 후:   {rolled_idx.tolist()}")
        print(f"  선택된 {local_output_size}개:   {selected_channels.tolist()}")
        
        # 실제 분할 실행
        local_parameters, param_idx = splitter.distribute(user_idx, model_rates)
        
        # param_idx에서 실제 선택된 채널 확인
        conv1_key = 'conv1.weight'
        if conv1_key in param_idx[0]:
            actual_output_idx, actual_input_idx = param_idx[0][conv1_key]
            print(f"  실제 선택:    {actual_output_idx.tolist()}")
            
            # 이전 라운드와 비교
            if round_num > 0:
                prev_roll = (round_num - 1) % output_size
                prev_rolled = torch.roll(model_idx, prev_roll, -1)
                prev_selected = prev_rolled[:local_output_size]
                
                new_channels = set(selected_channels.tolist()) - set(prev_selected.tolist())
                removed_channels = set(prev_selected.tolist()) - set(selected_channels.tolist())
                
                print(f"  🔄 변화: +{sorted(list(new_channels))} -{sorted(list(removed_channels))}")
            
            # 실제 텐서 크기 확인
            conv1_shape = local_parameters[0][conv1_key].shape
            print(f"  결과 크기:    {conv1_shape}")
        
        print("-" * 70)
        
        # 완전 순환 확인 (output_size 라운드 후 원점 복귀)
        if round_num == output_size - 1:
            print(f"🔄 {output_size}라운드 후 원점 복귀 확인:")
            next_roll = output_size % output_size  # 0이 됨
            next_rolled = torch.roll(model_idx, next_roll, -1)
            next_selected = next_rolled[:local_output_size]
            
            # 라운드 0과 비교
            round_0_roll = 0 % output_size
            round_0_rolled = torch.roll(model_idx, round_0_roll, -1)
            round_0_selected = round_0_rolled[:local_output_size]
            
            print(f"  라운드 {output_size} 선택: {next_selected.tolist()}")
            print(f"  라운드 0 선택:     {round_0_selected.tolist()}")
            print(f"  라운드 0과 같음: {torch.equal(next_selected, round_0_selected)}")
            break

if __name__ == "__main__":
    main()

import torch
print('torch', torch.__version__)
print('cuda_available', torch.cuda.is_available())
print('cuda_count', torch.cuda.device_count())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        try:
            print(i, torch.cuda.get_device_name(i))
        except Exception as e:
            print(i, 'name_error', e)

# 背景
huggingface上有大量的pytorch开源模型，mindspore在2.x版本之后接口逐渐与PyTorch类似，是否可以通过将PyTorch的模型脚本按照定义好的转换规则(可以持续完善)进行批量转换，通过转换后的模型脚本对MindSpore进行泛化验证，用于提前发现MindSpore的bug.
此思路目前存在两个挑战：
1、开源的PyTorch的模型中，存在调用第三方库，第三方库调用了pytorch的接口，转换到MindSpore时没有对应的三方库可直接替换。
2、MindSpore的接口和PyTorch的接口还是有细微的差异的，需要识别出此类差异，减少用例执行失败的误判（执行失败认为是bug,其实是本身框架设计的差异）

# 设计思路
整体流程,参考下图
屏幕截图_25-2-2026_20367_excalidraw.com.jpeg

# 功能模块
1、模型解耦模块：将包含第三方库代码的PyTorch模型解耦为纯PyTorch模型。
2、模型转换模块：将解耦后的纯PyTorch模型转换为MindSpore模型,参考PyTorch_MindSpore_API_MAPPING.md。
3、测试用例生成模块：根据转换后的模型代码，自动生成针对两个框架模型文件的测试用例，且测试用例中包含模型的输入、输出等，用于验证模型在两个框架上的运行结果是否一致。

# 功能模块设计
## 模型解耦模块
1、遍历PyTorch模型的所有模块，识别出调用了第三方库代码的模块。
2、将这些模块解耦为纯PyTorch模型，同时记录下模块中调用的第三方库代码。
3、将解耦后的纯PyTorch模型脚本保存。
4、代码调用逻辑以及接口使用方式尽量保持与原模型相同，避免引入额外的逻辑。

## 模型转换模块
1、遍历解耦后的纯PyTorch模型的代码，识别出调用PyTorch接口的地方，将其转换为MindSpore接口。转换规则参考PyTorch_MindSpore_API_MAPPING.md
2、将转换后的模型代码保存。

# 测试用例生成模块
Pytorch用例生成：
目标：确保解耦的pytorch模型代码在PyTorch+CPU(同时也支持GPU)环境上可正常运行。
规则：实例化模型(modulea类)，给定合理的输入tensor数据，确保可以正常执行
MindSpore用例生成：
目标：按照映射规则，确保生成的用例无逻辑错误。(执行失败有可能是MindSpore框架自身的限制或bug)
规则：与Pytorch用例归一，通过参数控制走pytorch或MindSpore流程。


# 目录结构
整体目录结构示例如下：
```
.
├── README.md
├── design_doc.md
├── models
│   ├── glm4v
│   │   ├── pytorch_code
│   │   │   ├── model.py
│   │   │   ├── utils.py
│   │   │   ├── config.py
│   │   ├── mindspore_code
│   │   │   ├── model.py
│   │   │   ├── utils.py
│   │   │   ├── config.py
│   │   ├── test_case
│   │   │   ├── test_glm4v.py
│   ├── qwen3
│   │   ├──...
└── requirements.txt
```
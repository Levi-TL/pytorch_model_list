2026.02.25:
1、解决每次需要我人工点确认的问题
2、目前cursor是分很多步逐步完成的，能否把流程串起来，让其一次性完成
3、agent在MindSpore上执行case失败，如何定界：1）框架限制(如功能确实，接口不支持) 2）接口参数不一致导致映射后的代码本身就有问题 3）MindSpore的bug （它可能不知道是mindspore的bug）
4、转化到MindSpore的代码跟PT的代码相差比较大,需要参考规范
image.png
5、为设计文档生成一个plan
# Smart Transcribe

## Workflow

```
[ 客户端 ]
    |
    | (POST录音请求)
    v
+-----------+                    +--------------+
|  FastAPI  |  ===============>  |   RabbitMQ   |
|   服务端   |                    |   异步消息队列 |
+-----------+                    +--------------+
                                        ||
                                        ||
                                        vv
                                +----------------+
                                |     Worker     |
                                +----------------+
                                |   处理转录任务   |
                                +----------------+
                                        ||
+----------------+                      ||
|  结果回调至后端  |  <=================  ||
+----------------+                      vv
                                +--------------+
                                |    Redis     |
                                |  任务状态备份  |
                                +--------------+
```

> 效果远超 **funasr**、**wespeaker**、**3D-Speaker **

1. 说话人首次分离.
2. 重叠结果提取.
3. 说话人二次分离提炼.
4. 二次分离提炼后, 重叠结果自适应.
5. 自适应调整: 分贝, 噪声.
6. 自适应 speaker 修正.
7. 目标说话人重叠提取.
8. ASR + punc.



## TODO

- [x] pyannote、funasr、wespeaker、3D-Speaker 分离效果验证
- [x] 标点
- [x] 重构已有结构
- [x] 依赖分离
- [x] 解耦各级联模块
- [x] speaker diarizer pipeline
- [x] asr、punc pipeline
- [x] dbfs、denoise pipeline
- [x] speaker emb、tse pipeline
- [x] 合理句子切分
- [x] 自适应降噪
- [x] 自适应分贝控制
- [x] 声纹提纯
- [x] 自适应speaker纠正
- [x] 重叠时的分离与提取
- [ ] 重叠分离后动态自适应speaker分配
- [x] 支持热词增强
- [ ] 动态ctc前缀热词搜索
- [x] 任务重复处理规避
- [x] 重叠结果扩容
- [ ] add kws
- [ ] asr 加 lm
- [ ] asr 数据增强
- [ ] GPU、CPU pipeline inf 解耦
- [ ] ~~声纹校验~~
- [x] worker gc
- [ ] ~~三方声音有效分割与提取~~
- [ ] 重启时的自检

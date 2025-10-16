import paddle
from models.densenet import generate_model

if __name__ == "__main__":
    x = paddle.randn(1, 1, 3, 224, 224)
    model = generate_model(169)
    try:
        input_spec = list(paddle.static.InputSpec.from_tensor(paddle.to_tensor(t)) for t in (x, ))
        paddle.jit.save(model, input_spec=input_spec, path="./model")
        print('[JIT] paddle.jit.save successed.')
        exit(0)
    except Exception as e:
        print('[JIT] paddle.jit.save failed.')
        raise e
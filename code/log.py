import logging

# 创建一个logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)  # 设置日志级别为DEBUG，这样DEBUG及以上级别的日志都会被记录

# 创建一个handler，用于写入日志文件
fh = logging.FileHandler('app.log')  # 创建一个文件处理器，将日志写入'app.log'文件
fh.setLevel(logging.DEBUG)  # 设置日志级别为DEBUG

# 再创建一个handler，用于输出到控制台
ch = logging.StreamHandler()  # 创建一个流处理器，将日志输出到控制台
ch.setLevel(logging.DEBUG)  # 设置日志级别为ERROR，这样只有ERROR及以上级别的日志才会被输出到控制台

# 定义handler的输出格式
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
fh.setFormatter(formatter)  # 将格式器绑定到文件处理器
ch.setFormatter(formatter)  # 将格式器绑定到流处理器

# 给logger添加handler
logger.addHandler(fh)  # 添加文件处理器
logger.addHandler(ch)  # 添加流处理器

# 记录一些日志
# logger.debug('This is a debug message')
# logger.info('This is an info message')
# logger.warning('This is a warning message')
# logger.error('This is an error message')
# logger.critical('This is a critical message')
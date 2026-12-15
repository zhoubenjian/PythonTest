'''
with 语句:
    Python 的上下文管理器语法，核心作用就是：自动帮你做资源清理，哪怕代码中间抛异常了也不会漏掉。
    它本质上就是把 try...finally 的套路封装起来了
'''
# 写文件
with open('demo.txt', 'w', encoding='utf-8') as f:
    f.write('第一行\n第二行\n')

# 读文件
with open('demo.txt', 'r', encoding='utf-8') as f:
    for line in f:
        print(line.strip())

# 读全部
with open('demo.txt', 'r', encoding='utf-8') as f:
    content = f.read()
    print(content)


# 同时操作多个文件（文件拷贝）
with open('demo.txt', 'r', encoding='utf-8') as fin, \
     open('demo_copy.txt', 'w', encoding='utf-8') as fout:
    for line in fin:
        fout.write(line.upper())
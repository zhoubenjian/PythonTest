'''
断言
'''

# 条件为真，正常执行
x = 10
assert x > 0
print('x is positive')

# 条件为假，触发断言错误
y = -5
assert y > 0, 'y is negative'

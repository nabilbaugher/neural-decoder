def solve(n):
    result = 0
    i = 0
    while n != 1:
        i += 1
        if n % 2 == 1:
            result += 2**i
        n = n // 2
    return result


print(solve(100))
print(solve(2))
print(solve(5))


# Rule 1: Always Test the "Zero" and "Negative" Case First
# Whenever you write a while loop or a range condition, immediately ask yourself: "What happens if the input is 0? What if it's negative?" Write an explicit guard clause for 0 right at the top.
# Rule 2: Validate Input Length & Type Early
# If a problem asks for a single character, check len(input) == 1. If it asks for an integer, verify it or handle ValueError exceptions. Never trust raw input.
# Rule 3: Choose the Simplest Tool for the Job
# If the input size is fixed (e.g., "a 3-digit number" or "two numbers"), use direct math (// and %). Save loops and lists for problems where the input size is dynamic or unknown ($N$ elements).
# Rule 4: Look Out for Ties and Boundaries
# Remember your brilliant catch with 555 vs 422! Always double-check how your code handles boundaries (strict < vs <=) and duplicate values.


# take the number input and print whether it's positive, negative or zero.

# a = int(input("Enter a number : "))

# if a > 0:
#     print("positive")
# elif a < 0:
#     print("negative")
# else:
#     print("zero")

#*************************************************************************

# a = input("Enter a character: ")

# if 'A' <= a <= 'Z':
#     print("Uppercase")
# elif 'a' <= a <= 'z':
#     print("Lowercase")
# elif '0' <= a <= '9':
#     print("Digit")
# else:
#     print("Special Character")


# a = input("Enter a character: ")

# if a.isupper():
#     print("Uppercase")
# elif a.islower():
#     print("Lowercase")
# elif a.isdigit():
#     print("Digit")
# else:
#     print("Special Character")


# year = int(input("Enter a year: "))

# # A year is a leap year if:
# # 1. It is divisible by 400, OR
# # 2. It is divisible by 4 AND NOT divisible by 100
# if (year % 400 == 0) or (year % 4 == 0 and year % 100 != 0):
#     print("Leap Year")
# else:
#     print("Not a Leap Year")


# a = int(input("Enter the hour : "))

# if 0 <= a < 6:
#     print("Good Night")
# elif 6 <= a < 12:
#     print("Good Morning")
# elif 12 <= a < 17:
#     print("Good Afternoon")
# elif 17 <= a <= 23:
#     print("Good Evening")
# else:
#     print("Invalid input")


# a = input("Enter your character : ")

# # Ensure the user entered strictly a single character
# if len(a) == 1:
#     if 'a' <= a <= 'm':
#         print("Between a and m")
#     elif 'n' <= a <= 'z':
#         print("Between n and z")
#     else:
#         print("Invalid input (Not a lowercase letter)")
# else:
#     print("Invalid input (Please enter only a single character)")

# day = int(input("Enter your day number : "))

# match day:
#     case 1:
#         print("Sunday")
#     case 2:
#         print("Monday")
#     case 3:
#         print("Tuesday")
#     case 4:
#         print("Wednesday")
#     case 5:
#         print("Thursday")
#     case 6:
#         print("Friday")
#     case 7:
#         print("Saturday")
#     case _:
#         print("Invalid Input")


# month = int(input("Enter your month number (1-12) : "))

# match month:
#     case 1 | 3 | 5 | 7 | 8 | 10 | 12:
#         print("31 days")
#     case 4 | 6 | 9 | 11:
#         print("30 days")
#     case 2:
#         print("28 days")
#     case _:
#         print("Invalid Input")


# num = input("Enter the number : ") # Keep it as a string first

# # Check if the length of the string equals the length of the set of its characters
# if len(set(num)) == len(num):
#     print("Distinct digits")
# else:
#     print("Not distinct digits")


# a = int(input("Enter the number : "))
# seen_digits = set()
# is_distinct = True

# temp = abs(a) # Handle negative numbers safely
# while temp > 0:
#     digit = temp % 10
#     if digit in seen_digits:
#         is_distinct = False
#         break
#     seen_digits.add(digit)
#     temp //= 10

# if is_distinct:
#     print("Distinct digits")
# else:
#     print("Not distinct digits")


# a = int(input("Enter the number : "))
# l = []

# temp = abs(a)

# while temp > 0:
#     digit = temp % 10
#     l.append(digit)
#     temp = temp // 10

# if len(l) != 3:
#     print("Invalid Input")
# elif l[1] >= l[0] and l[1] >= l[2]:
#     print("Second digit is largest")
# elif l[1] <= l[0] and l[1] <= l[2]:
#     print("Second digit is smallest")
# else:
#     print("Second digit is neither smallest nor largest")

# better approach 

# a = int(input("Enter the number : "))

# # Check if it is a valid 3-digit number (handling negatives with abs)
# if 100 <= abs(a) <= 999:
#     num = abs(a)
    
#     first = num // 100          # Extracts the hundreds place (e.g., 368 // 100 = 3)
#     middle = (num // 10) % 10   # Extracts the tens place (e.g., 368 // 10 = 36 -> 36 % 10 = 6)
#     last = num % 10             # Extracts the units place (e.g., 368 % 10 = 8)
    
#     if middle >= first and middle >= last:
#         print("Second digit is largest")
#     elif middle <= first and middle <= last:
#         print("Second digit is smallest")
#     else:
#         print("Second digit is neither smallest nor largest")
# else:
#     print("Invalid Input")

# brute force
# a = int(input("Enter the number : "))
# l = []
# temp = abs(a)

# while temp > 0:
#     digit = temp % 10
#     l.append(digit)
#     temp = temp // 10

# if(a == 0):
#     print("single digit")
# elif(len(l) == 1):
#     print("single digit")
# elif(len(l) == 2):
#     print("double digit")
# else:
#     print("multi digit")

# optimized approach 1:
# a = int(input("Enter the number : "))
# num = abs(a)

# if 0 <= num <= 9:
#     print("Single digit")
# elif 10 <= num <= 99:
#     print("Double digit")
# else:
#     print("Multi-digit")

# another approach :
# a = int(input("Enter the number : "))
# num_str = str(abs(a)) # Converts 45 -> "45", -45 -> "45"
# length = len(num_str)

# if length == 1:
#     print("Single digit")
# elif length == 2:
#     print("Double digit")
# else:
#     print("Multi-digit")


# x = int(input("Enter x value : "))

# if x < 0:
#     print("Invalid input")
# else:
#     is_perfect = False
#     i = 0
    
#     # Keep multiplying i by itself until i*i is greater than or equal to x
#     while i * i <= x:
#         if i * i == x:
#             is_perfect = True
#             break
#         i += 1
        
#     if is_perfect:
#         print("Perfect Square")
#     else:
#         print("Not a perfect square")



# x = input("Enter character value : ")

# if len(x) == 1:
#     if 'a' <= x <= 'z' or 'A' <= x <= 'Z':
#         print("It is a letter")
#     else:
#         print("It is not a letter (it's a symbol, number, or punctuation)")
# else:
#     print("Invalid input (Please enter strictly a single character)")


# hours = int(input("Enter hours (0-23) : "))
# minutes = int(input("Enter minutes (0-59) : "))

# # Use Level 4 logical operators (and) to validate the full time range
# if 0 <= hours <= 23 and 0 <= minutes <= 59:
#     if hours >= 12:
#         print("PM")
#     else:
#         print("AM")
# else:
#     print("Invalid time input")


# num = int(input("Enter your number (1-7) : "))

# match num:
#     case 1 | 7:
#         print("Weekend")
#     case 2 | 3 | 4 | 5 | 6:
#         print("Weekday")
#     case _:
#         print("Invalid input")


# password = input("Enter password : ")

# if(len(password) >= 8 and any(char.isdigit() for char in password)):
#     print("Valid password")
# else:
#     print("Invalid password")


# Take the three numbers (sides)
# a = int(input("Enter first side : "))
# b = int(input("Enter second side : "))
# c = int(input("Enter third side : "))

# # Put them in a list and sort them
# sides = sorted([a, b, c])

# # Now, sides[0] and sides[1] are the smaller legs, 
# # and sides[2] is strictly the largest (the hypotenuse)
# if sides[0]**2 + sides[1]**2 == sides[2]**2:
#     print("It forms a right-angled triangle")
# else:
#     print("It does not form a right-angled triangle")


# month = int(input("Enter month (1-12): "))
# day = int(input("Enter day: "))

# # Basic range validation
# if 1 <= month <= 12 and day > 0:
    
#     # Determine max days for the month using match-case OR patterns
#     match month:
#         case 1 | 3 | 5 | 7 | 8 | 10 | 12:
#             max_days = 31
#         case 4 | 6 | 9 | 11:
#             max_days = 30
#         case 2:
#             max_days = 28  # (Assuming standard year; leap years handle 29)
            
#     # Check if the entered day fits within the month's limit
#     if day <= max_days:
#         print("Valid date")
#     else:
#         print(f"Invalid day! This month only has {max_days} days.")
# else:
#     print("Invalid input")


# hour = int(input("Enter the hour value : "))
# minute = int(input("Enter the minute value : "))

# if((0 > hour or hour > 12) or (0 > minute or minute > 60)):
#     print("Invalid Input")
# else:
#     hour_angle = 30*hour + 0.5*minute
#     minute_angle = 6*minute
#     angle = abs(minute_angle - hour_angle)
#     smaller_angle = min(angle, 360 - angle)
#     print("The smaller angle between hour and minute is :", smaller_angle)

# a = int(input())
# b = int(input())
# c = int(input())

# li = [a, b, c]
# li.sort()

# # we can also use li = sorted([a, b, c])

# if(li[2] - li[1] == li[1] - li[0]):
#     print("The numbers are in AP")
# else:
#     print("The numbers are not in AP")

# a = int(input())
# b = int(input())
# c = int(input())

# li = sorted([a, b, c])

# # Cross-multiplication prevents division by zero and float errors: b^2 == a * c
# if li[1]**2 == li[0] * li[2]:
#     print("The numbers are in GP")
# else:
#     print("The numbers are not in GP")


# brute force and lengthy solution
# # here I have not included month wise constraints, we can include them too
# a1 = int(input("Enter the month : "))
# a2 = int(input("Enter the month : "))
# b1 = int(input("Enter the day : "))
# b2 = int(input("Enter the day : "))

# if(a1 > 0 and a1 < 13 and b1 > 0 and b1 < 32 and a2 > 0 and a2 < 13 and b2 > 0 and b2 < 32):
#     if(a1 > a2):
#         print("Date will come first is :", a2, b2)
#     elif(a2 > a1):
#         print("Date will come first is :", a1, b1)
#     else:
#         if(b1 > b2):
#             print("Date will come first is :", a2, b2)
#         elif(b2 > b1):
#             print("Date will come first is :", a1, b1)
#         else:
#             print("Both are exact same dates")
# else:
#     print("Invalid Input")

#smart solution
# a1 = int(input("Enter month 1 : "))
# b1 = int(input("Enter day 1 : "))
# a2 = int(input("Enter month 2 : "))
# b2 = int(input("Enter day 2 : "))

# if 1 <= a1 <= 12 and 1 <= b1 <= 31 and 1 <= a2 <= 12 and 1 <= b2 <= 31:
#     date1 = (a1, b1)
#     date2 = (a2, b2)
    
#     if date1 < date2:
#         print("Date will come first is :", a1, b1)
#     elif date2 < date1:
#         print("Date will come first is :", a2, b2)
#     else:
#         print("Both are exact same dates")
# else:
#     print("Invalid Input")


#century printing

# year = int(input("Enter the year : "))

# if year <= 0:
#     print("Invalid Input")
# else:
#     # Mathematical formula to find the century
#     century = (year - 1) // 100 + 1
    
#     # Determine the ordinal suffix (st, nd, rd, th)
#     # Special rule for 11th, 12th, and 13th centuries
#     if 11 <= century % 100 <= 13:
#         suffix = "th"
#     else:
#         last_digit = century % 10
#         match last_digit:
#             case 1:
#                 suffix = "st"
#             case 2:
#                 suffix = "nd"
#             case 3:
#                 suffix = "rd"
#             case _:
#                 suffix = "th"
                
#     print(f"{century}{suffix} century")


# for i in range(1, 11):
#     print(i)


# range(start, stop, step).
# for i in range(2, 101, 2):
#     print(i)


# n = int(input())

# # by formula
# a = n * (n + 1) // 2

# # by loop
# b = 0
# for i in range(1, n+1):
#     b = b + i

# # python shortcuts
# c = sum(range(1, n + 1))

# print(a)
# print(b)
# print(c)


# n = int(input("Enter a number : "))

# # by loop 
# a = 0
# for i in range(1, n+1):
#     if i % 2 == 0:
#         a += i

# # by sum function

# b = sum(range(2, n+1, 2))

# print(a)
# print(b)


# n = int(input("Enter the number : "))

# a = 1
# for i in range(1, n+1):
#     a *= i

# print(a)

# import math

# n = int(input("Enter the number : "))
# print(math.factorial(n))

# import math
# print(math.prod(range(1, n + 1)))


# # my approach
# n = int(input("Enter the number : "))

# l = []
# a = 1

# while n > 0:
#     temp = n % 10
#     l.append(temp)
#     n = n // 10

# for i in l:
#     a *= i

# print(a)

# # improved approach
# n = int(input("Enter the number : "))

# # Handle the 0 edge case explicitly
# if n == 0:
#     print(0)
# else:
#     product = 1
#     while n > 0:
#         product *= n % 10  # Extract last digit and multiply immediately
#         n //= 10           # Chop off the last digit
        
#     print(product)


# # brute force approach
# n = int(input("Enter the number : "))
# l = []
# s = ''

# if n == 0:
#     print(0)
# else:
#     while n > 0:
#         temp = n % 10
#         l.append(temp)
#         n = n // 10

#     for i in l:
#         s += str(i)
#     print(int(s))

# # optimized approach
# n = int(input("Enter the number : "))

# rev = 0
# while n > 0:
#     digit = n % 10
#     rev = (rev * 10) + digit
#     n //= 10

# print(rev)


# palindrome
# n = int(input("Enter the number : "))
# original_num = n

# rev = 0
# while n > 0:
#     digit = n % 10
#     rev = (rev * 10) + digit
#     n //= 10

# print(rev == original_num)


# armstrong number
# n = int(input("Enter the number : "))
# orignal = n
# l = []
# sum_n = 0

# while n > 0:
#     digit = n % 10
#     l.append(digit)
#     n //= 10

# a = len(l)

# for i in l:
#     t = i ** a
#     sum_n += t

# if(sum_n == orignal):
#     print("Armstrong number")
# else:
#     print("Not an Armstrong number")


# perfect number
# n = int(input("Enter the number : "))

# total = 0

# for i in range(1, n):
#     if n % i == 0:
#         total += i

# if(total == n):
#     print("Perfect Number")
# else:
#     print("Not a perfect number")



# for i in range(2, 100):
#     is_prime = True
#     for j in range(2, i):
#         if(i % j == 0):
#             is_prime = False
#     if(is_prime):
#         print(i)


# # check whether this is a prime number
# n = int(input("Enter the number : "))

# # Primes must be strictly greater than 1
# if n <= 1:
#     print("Not a prime number")
# else:
#     is_prime = True
    
#     for i in range(2, n):
#         if n % i == 0:
#             is_prime = False
#             break  # Found a factor, no need to keep checking!
            
#     # Print the final verdict *after* the loop is done
#     if is_prime:
#         print("Prime number")
#     else:
#         print("Not a prime number")


# fibonacci series : a3 = a1 + a2

# n = int(input("Enter the length of fibonacci series : "))
# a = 0
# b = 1

# if(n < 0):
#     print("Invalid Input")
# elif(n == 0 or n == 1):
#     print(0)
# elif(n == 2):
#     print(1)
# else:
#     print(a)
#     print(b)
#     for i in range(2, n):
#         i = a + b
#         a = b
#         b = i
#         print(i)


# smart approach
# n = int(input("Enter the length of Fibonacci series : "))

# if n <= 0:
#     print("Invalid Input")
# else:
#     a, b = 0, 1
#     for _ in range(n):
#         print(a, end=" ")
#         a, b = b, a + b
#     print()  # Just for a clean newline at the end


# Here is the brief 4-step architecture to break down any pattern question:

# 1. Row Loop (i): Set up an outer loop to control the rows from 0 to n-1 (or 1 to n).
# 2. Leading Spaces (Alignment): Print shrinking spaces first (usually n - i - 1 or n - i), using string multiplication or an inner loop.
# 3. Content Block: Print the actual characters (stars, numbers, or alternating symbols) whose count or sequence is a direct mathematical function of i (like i, 2*i + 1, etc.).
# 4. Newline: Call an empty print() at the end of every row iteration to move to the next line.

# # printing in same line
# n = int(input())
# for i in range(n):
#     print("*", end = "")
# print()


# n = int(input("Enter the number : "))

# for i in range(1, n+1):
#     print((n-i) * " ", end = "")
#     print("*" * i)


# n = int(input("Enter your number : "))

# for i in range(1, n+1):
#     print(2 * i * "*", end = "")
#     print()


# n = int(input("Enter your number : "))

# for i in range(n):
#     # Print the leading spaces[span_1](start_span)[span_1](end_span)
#     print(" " * (n - i - 1), end="")
    
#     # Print the odd number of stars (1, 3, 5, 7...)[span_2](start_span)[span_2](end_span)
#     print("*" * (2 * i + 1))


# n = int(input("Enter your number : "))

# for i in range(n):
#     print("b" * (n - i - 1), end="")
#     for j in range(2*i+1):
#         if j % 2 == 0:
#             print("*", end="")
#         else:
#             print("b", end="")
#     print()


# n = int(input("Enter the number : "))
# flag = 1

# for i in range(1, n + 1):
#   for j in range(1, i + 1):
#     print(flag, end=" ")
#     flag = 1 - flag  # Flips 1 to 0, or 0 to 1
#   print()


# n = int(input("Enter the number : "))

# c = "A"

# for i in range(1, n + 1):
#   for j in range(1, i + 1):
#     print(c, end=" ")
#     c = chr(ord(c) + 1)  # Get ASCII value, add 1, convert back to character[span_0](start_span)[span_0](end_span)
#   print()


# n = int(input("Enter the number : "))
# c = ord("A")  # Start with the ASCII value of 'A' (65)

# for i in range(n):
#   # Step 1: Print leading alignment spaces
#   print(" " * (n - i - 1), end="")

#   # Step 2: Print the continuous sequence of characters for this row
#   for j in range(2 * i + 1):
#     print(chr(c), end="")
#     c += 1  # Move to the next character in the alphabet

#   print()



# for i in range(1, 101):
#     s = 0
#     orig = i
#     while i > 0:
#         digit = i % 10
#         i = i // 10
#         s += digit
#     if(s % 3 == 0):
#         print(orig)
    


# n = int(input("Enter the number : "))

# for i in range(1, n+1):
#     count = 0
#     orig = i
#     while i > 0:
#         dig = i % 2
#         if(dig == 1):
#             count += 1
#         i = i // 2

#     if(count % 2 == 0):
#         print(orig)

# n = int(input("Enter the number : "))
# s1 = 1

# def num_print(num):
#     # base condition
#     print(num)
#     if(num == n):
#         return num
#     num_print(num)
#     s1 += 1

# num_print(s1)

# n = int(input("Enter the number : "))
# count = 0

# n = abs(n)

# if n == 0:
#     print(1)
# else:
#     while n > 0:
#         digit = n % 10
#         count += 1
#         n = n // 10
#     print(count)


#******************** Phase 4 Level 1 ***************************************

# k = int(input("Enter the value : "))
# k_count = 0
# arr = [1, 2, 1, 3, 2]

# for i in arr:
#     if k == i:
#         k_count = arr.index(i)
#         print(k_count)
#         break
# else:
#     print("Not found")

# arr = [1, 2, 3, 4, 5]
# seen = set()

# for x in arr:
#   if x in seen:
#     print("Duplicate Elements")
#     break
#   seen.add(x)
# else:
#   print("Unique Elements")

# import math

# arr = [1, 2, 3, 4, 5, 9]
# count = 0

# for i in arr:
#   if i >= 0:
#     root = math.isqrt(i)
#     if root * root == i:
#       count += 1

# print(count)


# arr = [-1, -2, 0, 3, 4, 5]

# if len(arr) > 0:
#     first = arr[0]
#     for i in range(len(arr)-1):
#         arr[i] = arr[i + 1]
#     arr[-1] = first
# print(arr)

# arr = [1, 1, 2]
# freq_arr = []
# freq = {}

# for i in arr:
#     freq[i] = freq.get(i, 0) + 1 # increment count of i

# for i in freq.values():
#     freq_arr.append(i)
# print(freq_arr)

# def bubble_sort(arr):
#   n = len(arr)
#   for i in range(n):
#     swapped = False
#     # Last i elements are already in place after i passes
#     for j in range(0, n - i - 1):
#       if arr[j] > arr[j + 1]:
#         arr[j], arr[j + 1] = arr[j + 1], arr[j]
#         swapped = True
#     # If a full pass makes zero swaps, the array is already sorted
#     if not swapped:
#       break
#   return arr


# nums = [1, 3, 5, 8]

# orig = []
# for i in nums:
#   orig.append(i)

# sorted_nums = bubble_sort(nums)
# print(orig == sorted_nums)  # [1, 3, 5, 8]

# arr = [8, 5, 3, 1]

# if len(arr) <= 1:
#     print("Sorted")
# else:
#     for i in range(0, len(arr) - 1):
#         if(arr[i] < arr[i+1]):
#             print("Not Sorted")
#             break
#     else:
#         print("Sorted")

# arr = [1, 5, 8, 8]

# if len(arr) < 2:
#     print("There is no second largest element")
# else:
#     largest = None
#     second_largest = None
#     for i in arr:
#         if largest is None or i > largest:
#             second_largest = largest
#             largest = i
#         elif i != largest and (second_largest is None or i > second_largest):
#             second_largest = i

#     if second_largest is None:
#         print("There is no second largest element")
#     else:
#         print(second_largest)


# arr = [1, 3, 5, 8, 8]

# if len(arr) < 2:
#     print("There are no largest and smallest elements")
# else:
#     smallest = arr[0]
#     largest = arr[0]

#     for x in arr:
#         if x > largest:
#             largest = x
#         if x < smallest:
#             smallest = x

#     print(largest - smallest)

# s = input("Enter the first string : ")

# count_upper = 0
# count_lower = 0

# if len(s) == 0:
#     print("Empty string")
# else:
#     for i in range(len(s)):
#         if s[i].isupper():
#             count_upper += 1
#         elif s[i].islower():
#             count_lower += 1
#     print(count_upper, count_lower)


from collections import Counter

# Count items in a list
fruits = ['apple', 'banana', 'apple', 'orange', 'banana', 'apple']
counts = Counter(fruits)
print(counts)
# Output: Counter({'apple': 3, 'banana': 2, 'orange': 1})

# Count characters in a string
letters = Counter("mississippi")
print(letters)
# Output: Counter({'i': 4, 's': 4, 'p': 2, 'm': 1})

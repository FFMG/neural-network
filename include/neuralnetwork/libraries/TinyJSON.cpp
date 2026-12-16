// Licensed to Florent Guelfucci under one or more agreements.
// Florent Guelfucci licenses this file to you under the MIT license.
// See the LICENSE file in the project root for more information.
#include "TinyJSON.h"

#if TJ_INCLUDE_STDVECTOR == 1
#include <algorithm>
#endif

#ifndef TJ_FALLTHROUGH
  #if defined(__cplusplus) && __cplusplus >= 201703L
    #define TJ_FALLTHROUGH [[fallthrough]]
  #elif defined(__clang__)
    #define TJ_FALLTHROUGH [[clang::fallthrough]]
  #elif defined(__GNUC__) && __GNUC__ >= 7
    #define TJ_FALLTHROUGH [[gnu::fallthrough]]
  #elif defined(_MSC_VER) && _MSC_VER >= 1900
    #include <sal.h>
    #define TJ_FALLTHROUGH __fallthrough
  #else
    #define TJ_FALLTHROUGH ((void)0)
  #endif
#endif

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <fstream>
#include <limits>

#if defined(_WIN32)
  #include <io.h>
#else
  #include <unistd.h>
  #if defined(__APPLE__)
    #include <fcntl.h>
  #endif
#endif
#include <sys/types.h>
#include <sys/stat.h>

static constexpr short TJ_MAX_NUMBER_OF_DIGGITS = 19;
// the largest exponent we accept when parsing, 1e100000 or 1e-100000, anything larger is rejected.
static constexpr long long TJ_MAX_EXPONENT = 100000;
static constexpr short TJ_DEFAULT_STRING_READ_SIZE = 10;
static constexpr unsigned int TJ_DEFAULT_STRING_MAX_READ_SIZE = 4294967295;

static constexpr TJCHAR TJ_NULL_TERMINATOR = '\0';

static constexpr TJCHAR TJ_UTF8_BOM0 = static_cast<TJCHAR>(0x0EF);
static constexpr TJCHAR TJ_UTF8_BOM1 = static_cast<TJCHAR>(0x0BB);
static constexpr TJCHAR TJ_UTF8_BOM2 = static_cast<TJCHAR>(0x0BF);

static constexpr TJCHAR TJ_ESCAPE_SINGLE_QUOTATION = static_cast<TJCHAR>(0x027);  // % x27 / ; "    quotation mark  U+0027
static constexpr TJCHAR TJ_ESCAPE_QUOTATION = static_cast<TJCHAR>(0x022);         // % x22 / ; "    quotation mark  U+0022
static constexpr TJCHAR TJ_ESCAPE_REVERSE_SOLIDUS = static_cast<TJCHAR>(0x05C);   // % x5C / ; \    reverse solidus U+005C
static constexpr TJCHAR TJ_ESCAPE_SOLIDUS = static_cast<TJCHAR>(0x02F);           // % x2F / ; /    solidus         U+002F
static constexpr TJCHAR TJ_ESCAPE_BACKSPACE = static_cast<TJCHAR>(0x008);         // % x62 / ; b    backspace       U+0008
static constexpr TJCHAR TJ_ESCAPE_FORM_FEED = static_cast<TJCHAR>(0x00C);         // % x66 / ; f    form feed       U+000C
static constexpr TJCHAR TJ_ESCAPE_LINE_FEED = static_cast<TJCHAR>(0x00A);         // % x6E / ; n    line feed       U+000A
static constexpr TJCHAR TJ_ESCAPE_CARRIAGE_RETURN = static_cast<TJCHAR>(0x00D);   // % x72 / ; r    carriage return U+000D
static constexpr TJCHAR TJ_ESCAPE_TAB = static_cast<TJCHAR>(0x009);               // % x74 / ; t    tab             U+0009
// static constexpr TJCHAR TJ_ESCAPE_HEXDIG = '\u1234';// % x75 4HEXDIG; uXXXX                U + XXXX

#ifdef _DEBUG
# if defined(_MSC_VER)
#   define TJASSERT(x) for(;;){ if(!(x)){ __debugbreak();}; break;}
#else
#   include  <assert.h>
#   define TJASSERT(x) for(;;){ assert(x); break;}
# endif
#else
# define TJASSERT(x) for(;;){break;}
#endif

#define TJ_CASE_SIGN          case '-': \
                              case '+': 

#define TJ_CASE_DIGIT         case '0': \
                              case '1': \
                              case '2': \
                              case '3': \
                              case '4': \
                              case '5': \
                              case '6': \
                              case '7': \
                              case '8': \
                              case '9': 

#define TJ_CASE_HEX           case '0': \
                              case '1': \
                              case '2': \
                              case '3': \
                              case '4': \
                              case '5': \
                              case '6': \
                              case '7': \
                              case '8': \
                              case '9': \
                              case 'a': \
                              case 'b': \
                              case 'c': \
                              case 'd': \
                              case 'e': \
                              case 'f': \
                              case 'A': \
                              case 'B': \
                              case 'C': \
                              case 'D': \
                              case 'E': \
                              case 'F': 

#define TJ_CASE_SPACE         case ' ':  \
                              case TJ_ESCAPE_TAB: \
                              case TJ_ESCAPE_LINE_FEED: \
                              case TJ_ESCAPE_CARRIAGE_RETURN:

#define TJ_CASE_START_STRING  case TJ_ESCAPE_QUOTATION:

#define TJ_CASE_COMMA         case ',':

#define TJ_CASE_COLON         case ':':

#define TJ_CASE_BEGIN_OBJECT  case '{':

#define TJ_CASE_END_OBJECT    case '}':

#define TJ_CASE_BEGIN_ARRAY   case '[':

#define TJ_CASE_END_ARRAY     case ']':

#define TJ_CASE_MAYBE_ESCAPE  case '\\':

#define TJ_CASE_SOLIDUS       case '/':

namespace TinyJSON
{
  static int tjchar_strlen(const TJCHAR* str)
  {
    int len = 0;
    while (str[len] != TJ_NULL_TERMINATOR)
    {
      len++;
    }
    return len;
  }

  /// <summary>
  /// A 1-based line and column position in a source, -1 if unknown.
  /// </summary>
  struct source_position
  {
    int _line;
    int _column;
  };

  /// <summary>
  /// Calculate the 1-based line and column of a position in the source.
  /// '\n', '\r\n' and a lone '\r' all count as a single new line.
  /// If either the start of the source or the position is unknown we return -1, -1.
  /// </summary>
  /// <param name="source_begin">The start of the source.</param>
  /// <param name="position">The position we want the line/column of.</param>
  /// <returns></returns>
  static source_position calculate_source_position(const TJCHAR* source_begin, const TJCHAR* position)
  {
    if (nullptr == source_begin || nullptr == position || position < source_begin)
    {
      return { -1, -1 };
    }

    source_position result = { 1, 1 };
    for (const TJCHAR* p = source_begin; p < position; ++p)
    {
      if (*p == TJ_NULL_TERMINATOR)
      {
        break;
      }
      if (*p == TJ_ESCAPE_CARRIAGE_RETURN)
      {
        if (p + 1 < position && *(p + 1) == TJ_ESCAPE_LINE_FEED)
        {
          // '\r\n' is a single new line, the '\n' will move us to the next line.
          continue;
        }
        ++result._line;
        result._column = 1;
        continue;
      }
      if (*p == TJ_ESCAPE_LINE_FEED)
      {
        ++result._line;
        result._column = 1;
        continue;
      }
      ++result._column;
    }
    return result;
  }

  static void report_file_open_error(const TJCHAR* file_path, int err_code, const parse_options& options)
  {
    const TJCHAR* prefix = nullptr;
    const TJCHAR* suffix = nullptr;
    if (err_code == ENOENT)
    {
      prefix = TJCHARPREFIX("File '");
      suffix = TJCHARPREFIX("' could not be found!");
    }
    else if (err_code == EACCES || err_code == EPERM)
    {
      prefix = TJCHARPREFIX("Access denied to file '");
      suffix = TJCHARPREFIX("'!");
    }
#ifdef EISDIR
    else if (err_code == EISDIR)
    {
      prefix = TJCHARPREFIX("File '");
      suffix = TJCHARPREFIX("' is a directory!");
    }
#endif
    else
    {
      prefix = TJCHARPREFIX("File '");
      suffix = TJCHARPREFIX("' could not be opened!");
    }

    int prefix_len = tjchar_strlen(prefix);
    int path_len = tjchar_strlen(file_path);
    int suffix_len = tjchar_strlen(suffix);
    int total_len = prefix_len + path_len + suffix_len;

    TJCHAR* msg = new TJCHAR[total_len + 1];

    for (int i = 0; i < prefix_len; ++i)
    {
      msg[i] = prefix[i];
    }
    for (int i = 0; i < path_len; ++i)
    {
      msg[prefix_len + i] = file_path[i];
    }
    for (int i = 0; i < suffix_len; ++i)
    {
      msg[prefix_len + path_len + i] = suffix[i];
    }
    msg[total_len] = TJ_NULL_TERMINATOR;

    options.callback_function(parse_options::message_type::error, msg, -1, -1);

    delete[] msg;
  }

  struct internal_dump_configuration
  {
    TJCHAR* _buffer;
    const formatting _formatting;
    const TJCHAR* _indent;
    int _buffer_pos;
    int _buffer_max_length;

    const TJCHAR* _item_separator;
    const TJCHAR* _key_separator;
    const TJCHAR* _value_quote;
    const TJCHAR* _key_quote;
    const TJCHAR* _new_line;
    const bool _escape_special_characters;
    bool _has_error;

    internal_dump_configuration(
      formatting formatting,
      const TJCHAR* indent,
      const TJCHAR* item_separator,
      const TJCHAR* key_separator,
      const TJCHAR* value_quote,
      const TJCHAR* key_quote,
      const TJCHAR* new_line,
      bool escape_special_characters
    ) :
      _formatting(formatting),
      _indent(indent),
      _item_separator(item_separator),
      _key_separator(key_separator),
      _value_quote(value_quote),
      _key_quote(key_quote),
      _new_line(new_line),
      _escape_special_characters(escape_special_characters),
      _has_error(false)
    {
      _buffer = nullptr;
      _buffer_max_length = _buffer_pos = 0;
    }
  };

  ///////////////////////////////////////
  // Parse result.
  class ParseResult
  {
  public:
    ParseResult(const parse_options& parse_options) :
      _exception_message(nullptr),
      _options(parse_options),
      _depth(0),
      _source_begin(nullptr),
      _line(-1),
      _column(-1)
    {
    }

    ParseResult(const ParseResult& parse_result) = delete;
    ParseResult& operator=(const ParseResult& parse_result) = delete;

    ~ParseResult()
    {
      free_exception_message();
    }

    void push_depth()
    {
      ++_depth;
    }

    void pop_depth()
    {
      --_depth;
    }

    unsigned int current_depth() const
    {
      return _depth;
    }

    /// <summary>
    /// Set where the source starts, all the line/column positions are relative to this.
    /// </summary>
    /// <param name="source_begin"></param>
    void set_source_begin(const TJCHAR* source_begin)
    {
      _source_begin = source_begin;
    }

    /// <summary>
    /// Assign a parse error message without a known position.
    /// </summary>
    /// <param name="parse_exception_message"></param>
    void assign_exception_message(const char* parse_exception_message)
    {
      assign_exception_message(nullptr, parse_exception_message);
    }

    /// <summary>
    /// Assign a parse error message at a given position in the source.
    /// </summary>
    /// <param name="position">Where in the source the error happened.</param>
    /// <param name="parse_exception_message"></param>
    void assign_exception_message(const TJCHAR* position, const char* parse_exception_message)
    {
      free_exception_message();
      if (parse_exception_message != nullptr)
      {
        auto length = strlen(parse_exception_message);
        _exception_message = new char[length + 1];
        std::strcpy(_exception_message, parse_exception_message);
      }
      const auto position_in_source = calculate_source_position(_source_begin, position);
      _line = position_in_source._line;
      _column = position_in_source._column;
    }

    void assign_exception_message_and_throw(const char* parse_exception_message)
    {
      assign_exception_message(parse_exception_message);
      throw_if_exception();
    }

    void assign_exception_message_and_throw(const TJCHAR* position, const char* parse_exception_message)
    {
      assign_exception_message(position, parse_exception_message);
      throw_if_exception();
    }

    void throw_if_exception()
    {
      if (!has_exception_message())
      {
        return;
      }
      _options.callback_function(parse_options::message_type::fatal, _exception_message, _line, _column);
      if (!_options.throw_exception)
      {
        return;
      }
      throw TJParseException(_exception_message, _line, _column);
    }

    /// <summary>
    /// Raise a non fatal message at a given position in the source.
    /// </summary>
    /// <param name="message_type"></param>
    /// <param name="position">Where in the source the message was raised.</param>
    /// <param name="message"></param>
    void raise(parse_options::message_type message_type, const TJCHAR* position, const TJCHAR* message) const
    {
      const auto position_in_source = calculate_source_position(_source_begin, position);
      _options.callback_function(message_type, message, position_in_source._line, position_in_source._column);
    }

    bool has_exception_message() const
    {
      return _exception_message != nullptr;
    }

    const parse_options& options() const
    {
      return _options;
    }

  protected:
    void free_exception_message() noexcept
    {
      if (_exception_message != nullptr)
      {
        delete[] _exception_message;
        _exception_message = nullptr;
      }
    }

    char* _exception_message;
    parse_options _options;
    unsigned int _depth;
    const TJCHAR* _source_begin;
    int _line;
    int _column;
  };

  ///////////////////////////////////////
  // Write result.
  class WriteResult
  {
  public:
    WriteResult(const write_options& write_options) :
      _exception_message(nullptr),
      _options(write_options)
    {
    }

    WriteResult(const WriteResult& parse_result) = delete;
    WriteResult& operator=(const WriteResult& parse_result) = delete;

    ~WriteResult()
    {
      free_exception_message();
    }

    /// <summary>
    /// Assign a write error message.
    /// </summary>
    /// <param name="write_exception_message"></param>
    void assign_exception_message(const char* write_exception_message)
    {
      free_exception_message();
      if (write_exception_message != nullptr)
      {
        auto length = strlen(write_exception_message);
        _exception_message = new char[length + 1];
        std::strcpy(_exception_message, write_exception_message);
      }
    }

    void assign_exception_message_and_throw(const char* parse_exception_message)
    {
      assign_exception_message(parse_exception_message);
      throw_if_exception();
    }

    void throw_if_exception()
    {
      if (!_options.throw_exception)
      {
        return;
      }
      if (!has_exception_message())
      {
        return;
      }
      throw TJWriteException(_exception_message);
    }

    bool has_exception_message() const
    {
      return _exception_message != nullptr;
    }

    const write_options& options() const
    {
      return _options;
    }

  protected:
    void free_exception_message() noexcept
    {
      if (_exception_message != nullptr)
      {
        delete[] _exception_message;
        _exception_message = nullptr;
      }
    }

    char* _exception_message;
    const write_options& _options;
  };

  ///////////////////////////////////////
  /// Parsing Exception
  TJParseException::TJParseException(const char* message, int line, int column) :
    _message(nullptr),
    _line(line),
    _column(column)
  {
    assign_message(message);
  }

  TJParseException::TJParseException(const TJParseException& exception)
    : _message(nullptr),
    _line(-1),
    _column(-1)
  {
    *this = exception;
  }

  TJParseException::~TJParseException() noexcept
  {
    free_message();
  }

  TJParseException& TJParseException::operator=(const TJParseException& exception)
  {
    if (this != &exception)
    {
      assign_message(exception._message);
      _line = exception._line;
      _column = exception._column;
    }
    return *this;
  }

  const char* TJParseException::what() const noexcept
  {
    return _message == nullptr ? "Unknown" : _message;
  }

  int TJParseException::line() const noexcept
  {
    return _line;
  }

  int TJParseException::column() const noexcept
  {
    return _column;
  }

  void TJParseException::assign_message(const char* message)
  {
    free_message();
    if (message != nullptr)
    {
      auto length = strlen(message);
      _message = new char[length + 1];
      std::strcpy(_message, message);
    }
  }

  void TJParseException::free_message() noexcept
  {
    if (_message != nullptr)
    {
      delete[] _message;
      _message = nullptr;
    }
  }

  ///////////////////////////////////////
  /// Write Exception
  TJWriteException::TJWriteException(const char* message) :
    _message(nullptr)
  {
    assign_message(message);
  }

  TJWriteException::TJWriteException(const TJWriteException& exception)
    : _message(nullptr)
  {
    *this = exception;
  }

  TJWriteException::~TJWriteException() noexcept
  {
    free_message();
  }

  TJWriteException& TJWriteException::operator=(const TJWriteException& exception)
  {
    if (this != &exception)
    {
      assign_message(exception._message);
    }
    return *this;
  }

  const char* TJWriteException::what() const noexcept
  {
    return _message == nullptr ? "Unknown" : _message;
  }

  void TJWriteException::assign_message(const char* message)
  {
    free_message();
    if (message != nullptr)
    {
      auto length = strlen(message);
      _message = new char[length + 1];
      std::strcpy(_message, message);
    }
  }

  void TJWriteException::free_message() noexcept
  {
    if (_message != nullptr)
    {
      delete[] _message;
      _message = nullptr;
    }
  }

#if TJ_INCLUDE_STDVECTOR != 1
  ///////////////////////////////////////
  /// Protected Array class.
  class TJList
  {
  public:
    TJList()
      :
      _values(nullptr),
      _number_of_items(0),
      _capacity(1)
    {
    }

    virtual ~TJList()
    {
      clean();
    }

    /// <summary>
    /// Add an item to our array, grow if needed.
    /// </summary>
    /// <param name="value"></param>
    void add(TJValue* value)
    {
      if (nullptr == _values)
      {
        //  first time using the array.
        _values = new TJValue * [_capacity];
      }
      while (_number_of_items >= _capacity)
      {
        grow();
      }
      _values[_number_of_items++] = value;
    }

    /// <summary>
    /// Get the size of the array, (not the capacity).
    /// </summary>
    /// <returns></returns>
    unsigned int size() const
    {
      return _number_of_items;
    }

    /// <summary>
    /// Get a value at an index.
    /// </summary>
    /// <param name="index"></param>
    /// <returns></returns>
    TJValue* at(unsigned int index) const
    {
      return index < _number_of_items ? _values[index] : nullptr;
    }

    /// <summary>
    /// Remove an item at a certain position.
    /// </summary>
    /// <param name="index"></param>
    void remove_at(unsigned int index)
    {
      if (index >= _number_of_items)
      {
        return;
      }
      delete _values[index];
      if (index < _number_of_items - 1)
      {
        memmove(&_values[index], &_values[index + 1], (_number_of_items - index - 1) * sizeof(TJValue*));
      }
      --_number_of_items;
    }
  private:
    /// <summary>
    /// The pointers we will take ownership of.
    /// </summary>
    TJValue** _values;

    /// <summary>
    /// The number of items in the array
    /// </summary>
    unsigned int _number_of_items;

    /// <summary>
    /// The capacity
    /// </summary>
    unsigned int _capacity;

    /// <summary>
    /// Delete all the pointers in the array and the array itself.
    /// </summary>
    void clean()
    {
      if (nullptr == _values)
      {
        return;
      }
      for (unsigned int i = 0; i < _number_of_items; ++i)
      {
        delete _values[i];
      }
      delete[] _values;
      _values = nullptr;
    }

    /// <summary>
    /// Grow the array by nultiplying the capacity by 2.
    /// </summary>
    void grow()
    {
      _capacity = _capacity << 1;

      // create the new container
      TJValue** temp_values = new TJValue * [_capacity];

      // just move the data from one to the other as we wil take ownership of it.
      memmove(temp_values, _values, _number_of_items * sizeof(TJValue*));

      // clean up the old value and point it to the temp value.
      delete[] _values;
      _values = temp_values;
    }

    // no copies.
    TJList(const TJList&) = delete;
    TJList& operator=(const TJList&) = delete;
    TJList& operator=(TJList&&) = delete;
  };

  ///////////////////////////////////////
  /// Protected Array class.
  class TJDictionary
  {
  private:
    /// <summary>
    /// The dictionary data, the key and the index of the value
    /// </summary>
    struct dictionary_data
    {
      unsigned int _value_index;
      const TJCHAR* _key;
    };

    /// <summary>
    /// Structure that return the dictionary index, (or the nearest one)
    /// and the flag 'was_found' tells us if the actual value was located.
    /// </summary>
    struct search_result {
      int _dictionary_index;
      bool _was_found;
    };

  public:
    TJDictionary()
      :
      _values(nullptr),
      _values_dictionary_cs(nullptr),
      _values_dictionary_ci(nullptr),
      _number_of_items(0),
      _number_of_items_dictionary_cs(0),
      _number_of_items_dictionary_ci(0),
      _capacity(1)
    {
    }

    virtual ~TJDictionary()
    {
      clean();
    }

    /// <summary>
    /// Remove a value at a certain value.
    /// </summary>
    /// <param name="key"></param>
    /// <returns></returns>
    bool pop(const TJCHAR* key)
    {
      // get the index of both values, the case sentitive one
      // is the one we want to remove
      auto binary_search_result_cs = binary_search(key, true);
      auto dictionary_index_cs = binary_search_result_cs._dictionary_index;
      int value_index_cs = binary_search_result_cs._was_found ? _values_dictionary_cs[dictionary_index_cs]._value_index : -1;

      // the case insensitive one is a little more complex.
      // if we have "a" and "A" in our database and we want to pop("a")
      // then we have to make sure that we get the correct one.
      auto binary_search_result_ci = binary_search(key, false);
      auto dictionary_index_ci = binary_search_result_ci._dictionary_index;
      int value_index_ci = binary_search_result_ci._was_found ? _values_dictionary_ci[dictionary_index_ci]._value_index : -1;

      // if we have no indexes then we have noting to pop.
      if (value_index_cs == -1)
      {
        return false;
      }

      // surely if we have one we must have the other.
      TJASSERT(value_index_ci != -1);

      // if both indexes are the same, then we can just remove them.
      if (value_index_cs == value_index_ci)
      {
        /// life is good, we are all pointing at the same code.
        // so we can remove both values at the indexes we found aleady.
        remove_dictionary_data_by_dictionary_index
        (
          binary_search_result_cs._dictionary_index,
          _number_of_items_dictionary_cs,
          _values_dictionary_cs
        );
        remove_dictionary_data_by_dictionary_index
        (
          binary_search_result_ci._dictionary_index,
          _number_of_items_dictionary_ci,
          _values_dictionary_ci
        );
      }
      else
        if (value_index_cs != value_index_ci)
        {
          // this is a bit more difficult, while we found the exact match
          // there seem to be a case insensitive match as well.
          // so we now have to remove it by index.

          // we know that the case sensitive one was found ... so it can be removed.
          remove_dictionary_data_by_dictionary_index
          (
            binary_search_result_cs._dictionary_index,
            _number_of_items_dictionary_cs,
            _values_dictionary_cs
          );

          // the issue is the one that is not case sensitive, we nee to remove the correct one.
          remove_dictionary_data_by_value_index(
            value_index_cs,
            _number_of_items_dictionary_ci,
            _values_dictionary_ci
          );
        }

      // shift the value to the right and update the counter.
      shift_value_right(value_index_cs);
      --_number_of_items;
      return true;
    }

    /// <summary>
    /// Initialise all the values.
    /// We only do it when needed.
    /// </summary>
    void initilize()
    {
      _values = new TJMember * [_capacity];
      _values_dictionary_cs = new dictionary_data[_capacity];
      _values_dictionary_ci = new dictionary_data[_capacity];
      _number_of_items = 0;
      _number_of_items_dictionary_cs = 0;
      _number_of_items_dictionary_ci = 0;
    }

    /// <summary>
    /// set a value in our dictionary, if the value exists, (by name)
    /// we will replace the old value with the new value.
    /// </summary>
    void set(TJMember* value, const parse_options& options)
    {
      if (set_or_replace(value))
      {
        options.callback_function(parse_options::message_type::trace, TJCHARPREFIX("Duplicate key found, overwriting."), -1, -1);
      }
    }

    /// <summary>
    /// set a value in our dictionary, if the value exists, (by name)
    /// we will replace the old value with the new value.
    /// </summary>
    /// <returns>True if an existing value was replaced.</returns>
    bool set_or_replace(TJMember* value)
    {
      if (nullptr == _values)
      {
        initilize();
      }

      const TJCHAR* key = value->name();
      if (nullptr == key)
      {
        if (_number_of_items == _capacity)
        {
          grow();
        }
        _values[_number_of_items++] = value;
        return false;
      }

      // check if the key already exists, if it does simply update the value.
      // we need to update the values in both case sensitive and insensitive
      auto binary_search_result_cs = binary_search(key, true);
      if (true == binary_search_result_cs._was_found)
      {
        replace_dictionaries_data(value, binary_search_result_cs._dictionary_index);
        return true;
      }

      // check if the value can be added.
      // if not grow both the dictionary and the value.
      if (_number_of_items == _capacity)
      {
        grow();
      }

      // get the value index.
      auto value_index = _number_of_items++;
      _values[value_index] = value;

      ///
      // Add the item to the case sensitive dictionary
      // 
      //  shift everything to the left.
      auto dictionary_index_cs = binary_search_result_cs._dictionary_index;
      // check that we will have space.
      TJASSERT((_number_of_items_dictionary_cs + 1) <= _capacity);

      // add the dictionary index value
      add_dictionary_data(
        key,
        value_index,
        dictionary_index_cs,
        _values_dictionary_cs,
        _number_of_items_dictionary_cs
      );

      // we will also need the ci data
      auto binary_search_result_ci = binary_search(key, false);

      //  shift everything to the left.
      auto dictionary_index_ci = binary_search_result_ci._dictionary_index;

      // if this item exists already, we are inserting at the same spot
      // but it does not matter as we will be shifting things around.

      // check that we will have space.
      TJASSERT((_number_of_items_dictionary_ci + 1) <= _capacity);

      // add the dictionary index value
      add_dictionary_data(
        key,
        value_index,
        dictionary_index_ci,
        _values_dictionary_ci,
        _number_of_items_dictionary_ci
      );
      return false;
    }

    /// <summary>
    /// Get the size of the array, (not the capacity).
    /// </summary>
    /// <returns></returns>
    unsigned int size() const
    {
      return _number_of_items;
    }

    /// <summary>
    /// Get a value at an index.
    /// </summary>
    /// <param name="index"></param>
    /// <returns></returns>
    TJMember* at(unsigned int index) const
    {
      return index < _number_of_items ? _values[index] : nullptr;
    }

    /// <summary>
    /// Find a single value using the given lambda function to compare,
    /// </summary>
    /// <typeparam name="Compare"></typeparam>
    /// <param name="compare"></param>
    /// <returns></returns>
    TJMember* at(const TJCHAR* key, bool case_sensitive) const
    {
      // look in the dictionary depending on the case sensitivity.
      auto binary_search_result = binary_search(key, case_sensitive);

      // if we found it, return the actual index value.
      int index = binary_search_result._was_found ?
        (case_sensitive ?
          _values_dictionary_cs[binary_search_result._dictionary_index]._value_index
          :
          _values_dictionary_ci[binary_search_result._dictionary_index]._value_index
          )
        : -1;

      return index != -1 ? _values[index] : nullptr;
    }

  private:
    /// <summary>
    /// The pointers we will take ownership of.
    /// </summary>
    TJMember** _values;

    /// <summary>
    /// The key value pairs to help case sensitive binary search.
    /// </summary>
    dictionary_data* _values_dictionary_cs;

    /// <summary>
    /// The key value pairs to help case insensitive binary search.
    /// </summary>
    dictionary_data* _values_dictionary_ci;

    /// <summary>
    /// The number of items in the array
    /// </summary>
    unsigned int _number_of_items;

    /// <summary>
    /// The current number of items in the case sensitive dictionary
    /// This might not always be the same, (for a brief time)
    /// As the number of items
    /// </summary>
    unsigned int _number_of_items_dictionary_cs;

    /// <summary>
    /// The current number of items in the case insensitive dictionary
    /// This might not always be the same, (for a brief time)
    /// As the number of items
    /// </summary>
    unsigned int _number_of_items_dictionary_ci;

    /// <summary>
    /// The capacity of both the dictionary and the values.
    /// When we grow the value we grow both dictionaries as well.
    /// </summary>
    unsigned int _capacity;

    /// <summary>
    /// Update the value of the key for a given dictionary.
    /// </summary>
    /// <param name="key"></param>
    /// <param name="dictionary_index"></param>
    /// <param name="dictionary"></param>
    static void replace_dictionary_data
    (
      const TJCHAR* key,
      unsigned int dictionary_index,
      dictionary_data*& dictionary
    )
    {
      // we also need to update the name as we are now pointing somewhere else
      dictionary[dictionary_index]._key = key;
    }

    /// <summary>
    /// Delete all the pointers in the arrays and the array themselves.
    /// </summary>
    void clean()
    {
      if (nullptr == _values)
      {
        return;
      }

      for (unsigned int i = 0; i < _number_of_items; ++i)
      {
        delete _values[i];
      }

      // clean up the old values and point it to the temp values.
      delete[] _values;
      _values = nullptr;

      delete[] _values_dictionary_cs;
      _values_dictionary_cs = nullptr;

      delete[] _values_dictionary_ci;
      _values_dictionary_ci = nullptr;
    }

    /// <summary>
    /// Grow the array and the dictionary array by nultiplying the capacity by 2.
    /// </summary>
    void grow()
    {
      // grow the capacity
      _capacity = _capacity << 1;
      TJASSERT(_capacity > _number_of_items);

      // create the new containers as temp containers
      auto temp_values = new TJMember * [_capacity];
      auto temp_values_dictionary_cs = new dictionary_data[_capacity];
      auto temp_values_dictionary_ci = new dictionary_data[_capacity];

      // just move the data from one to the other as we will take ownership of it.
      memmove(temp_values, _values, _number_of_items * sizeof(TJMember*));
      memmove(temp_values_dictionary_cs, _values_dictionary_cs, _number_of_items_dictionary_cs * sizeof(dictionary_data));
      memmove(temp_values_dictionary_ci, _values_dictionary_ci, _number_of_items_dictionary_ci * sizeof(dictionary_data));

      // replace the old values
      delete[] _values;
      _values = temp_values;

      // replace the old dictionary values.
      delete[] _values_dictionary_cs;
      _values_dictionary_cs = temp_values_dictionary_cs;

      // replace the old dictionary values.
      delete[] _values_dictionary_ci;
      _values_dictionary_ci = temp_values_dictionary_ci;
    }

    /// <summary>
    /// Remove a directory index at a given entry
    /// </summary>
    /// <param name="key">The key we are looking to remove.</param>
    /// <param name="case_sensitive">If we want to remove it from the case sensitive dictionary or not.</param>
    bool remove_dictionary_data(const TJCHAR* key, bool case_sensitive)
    {
      // search for the key 
      auto binary_search_result = binary_search(key, case_sensitive);
      if (false == binary_search_result._was_found)
      {
        return false;
      }

      if (case_sensitive == true)
      {
        remove_dictionary_data_by_dictionary_index
        (
          binary_search_result._dictionary_index,
          _number_of_items_dictionary_cs,
          _values_dictionary_cs
        );
        return true;
      }

      remove_dictionary_data_by_dictionary_index
      (
        binary_search_result._dictionary_index,
        _number_of_items_dictionary_ci,
        _values_dictionary_ci
      );
      return true;
    }

    /// <summary>
    /// Remove a dictionary entry at a given index.
    /// </summary>
    /// <param name="dictionary_index">The dictionary index.</param>
    /// <param name="dictionary_size"></param>
    /// <param name="dictionary">The dictionary we will be looking in</param>
    static void remove_dictionary_data_by_dictionary_index
    (
      const unsigned int dictionary_index,
      unsigned int& dictionary_size,
      dictionary_data*& dictionary
    )
    {
      auto index = dictionary[dictionary_index]._value_index;
      remove_dictionary_data(
        dictionary_index,
        dictionary,
        dictionary_size
      );

      // finally we need to move all the index _after_ the dictionary index down by one.
      uppdate_dictionary_data_by_value_index(
        index,
        dictionary_size,
        dictionary
      );
    }

    /// <summary>
    /// Remove a dictionary entry given the value index we are looking for.
    /// </summary>
    /// <param name="index">The value index we are looking for.</param>
    /// <param name="dictionary_size"></param>
    /// <param name="dictionary">The dictionary we will be looking in</param>
    static void remove_dictionary_data_by_value_index(
      const unsigned int index,
      unsigned int& dictionary_size,
      dictionary_data*& dictionary
    )
    {
      // finally we need to move all the index _after_ the dictionary index down by one.
      for (unsigned int i = 0; i < dictionary_size; ++i)
      {
        auto value_index = dictionary[i]._value_index;
        if (value_index != index)
        {
          continue;
        }
        shift_dictionary_right(value_index, dictionary, dictionary_size);

        // update the counter
        --dictionary_size;

        // finally we need to move all the index _after_ the dictionary index down by one.
        uppdate_dictionary_data_by_value_index(
          value_index,
          dictionary_size,
          dictionary
        );

        // we have to get out as we removed them one and only.
        return;
      }
    }

    /// <summary>
    /// As we removed a value index we need to shift all the value indexes
    /// That are past the value index.
    /// </summary>
    /// <param name="index"></param>
    /// <param name="dictionary_size"></param>
    /// <param name="dictionary"></param>
    static void uppdate_dictionary_data_by_value_index(
      const unsigned int index,
      const unsigned int dictionary_size,
      dictionary_data*& dictionary
    )
    {
      // finally we need to move all the index _after_ the dictionary index down by one.
      for (unsigned int i = 0; i < dictionary_size; ++i)
      {
        if (dictionary[i]._value_index >= index)
        {
          --dictionary[i]._value_index;
        }
      }
    }

    /// <summary>
    /// Replace both the dictionarry data.
    /// </summary>
    /// <param name="value"></param>
    /// <param name="dictionary_index_cs"></param>
    void replace_dictionaries_data(TJMember* value, unsigned int dictionary_index_cs)
    {
      // we need to search the case insensitive one now
      // this is because the key is actually shared around.
      // so we first look for it ... then we replace it.
      auto binary_search_result_ci = binary_search(value->name(), false);

      auto index = _values_dictionary_cs[dictionary_index_cs]._value_index;
      if (_values[index] != value)
      {
        delete _values[index];
        _values[index] = value;
      }
      replace_dictionary_data(value->name(), dictionary_index_cs, _values_dictionary_cs);

      // remove the case insensitive
      auto dictionary_index_ci = binary_search_result_ci._dictionary_index;
      TJASSERT(true == binary_search_result_ci._was_found);
      if (true == binary_search_result_ci._was_found)
      {
        TJASSERT(dictionary_index_ci == static_cast<int>(dictionary_index_cs));
        replace_dictionary_data(value->name(), dictionary_index_ci, _values_dictionary_ci);
      }
    }

    /// <summary>
    /// Remove a single dictionary entry shift the data.
    /// </summary>
    /// <param name="dictionary_index"></param>
    /// <param name="dictionary"></param>
    /// <param name="dictionary_size"></param>
    static void remove_dictionary_data(
      unsigned int dictionary_index,
      dictionary_data*& dictionary,
      unsigned int& dictionary_size
    )
    {
      shift_dictionary_right(dictionary_index, dictionary, dictionary_size);

      // we don't have any cleanup to do so we just subtract the index.
      --dictionary_size;
    }

    /// <summary>
    /// Add the value to the dictionary
    /// </summary>
    /// <param name="key"></param>
    /// <param name="value_index"></param>
    /// <param name="dictionary_index"></param>
    static void add_dictionary_data(
      const TJCHAR* key,
      unsigned int value_index,
      unsigned int dictionary_index,
      dictionary_data*& dictionary,
      unsigned int& dictionary_size
    )
    {
      shift_dictionary_left(
        dictionary_index,
        dictionary,
        dictionary_size
      );

      // build the new dictionary dta data
      dictionary_data dictionary_data = { value_index, key };

      // finally set the dictionary at the correct value
      dictionary[dictionary_index] = dictionary_data;
      ++dictionary_size;
    }

    /// <summary>
    /// Custom case compare that probably will not work with
    /// locals and so on.
    /// </summary>
    /// <param name="s1"></param>
    /// <param name="s2"></param>
    /// <returns></returns>
    static int case_compare(const TJCHAR* s1, const TJCHAR* s2, bool case_sensitive)
    {
      if (true == case_sensitive)
      {
        while (*s1 == *s2)
        {
          if (*s1++ == TJ_NULL_TERMINATOR)
          {
            return 0;
          }
          ++s2;
        }
        return (*s1 < *s2) ? -1 : 1;
      }

      while (tolower(static_cast<unsigned char>(*s1)) == tolower(static_cast<unsigned char>(*s2)))
      {
        if (*s1++ == TJ_NULL_TERMINATOR)
        {
          return 0;
        }
        ++s2;
      }
      return tolower(static_cast<unsigned char>(*s1)) - tolower(static_cast<unsigned char>(*s2));
    }

    /// <summary>
    /// Do a binary search and return either the exact location of the item
    /// or the location of the item we should insert in the dictionary if we want to keep 
    /// the key order valid.
    /// </summary>
    /// <param name="key"></param>
    /// <param name="case_sensitive">If the search is case sensitive or not.</param>
    /// <returns></returns>
    search_result binary_search(const TJCHAR* key, bool case_sensitive) const
    {
      if (case_sensitive == true)
      {
        return binary_search(key, _values_dictionary_cs, _number_of_items_dictionary_cs, true);
      }
      return binary_search(key, _values_dictionary_ci, _number_of_items_dictionary_ci, false);
    }

    /// <summary>
    /// Do a binary search and return either the exact location of the item
    /// or the location of the item we should insert in the dictionary if we want to keep 
    /// the key order valid.
    /// </summary>
    /// <param name="key"></param>
    /// <param name="dictionary"></param>
    /// <param name="dictionary_size"></param>
    /// <param name="case_sensitive"></param>
    /// <returns></returns>
    static search_result binary_search(
      const TJCHAR* key,
      const dictionary_data* dictionary,
      const unsigned int dictionary_size,
      bool case_sensitive
    )
    {
      if (dictionary_size == 0)
      {
        //  we have no data, so we have to put it in the first place.
        search_result result = {};
        result._was_found = false;
        result._dictionary_index = 0;
        return result;
      }

      int first = 0;
      int last = dictionary_size - 1;
      int middle = 0;
      while (first <= last)
      {
        // the middle is the floor.
        middle = static_cast<unsigned int>(first + (last - first) / 2);
        // we do not want duplicate keys
        auto compare = case_compare(dictionary[middle]._key, key, case_sensitive);
        if (compare == 0)
        {
          search_result result = {};
          result._was_found = true;
          result._dictionary_index = middle;
          return result;
        }
        if (compare < 0)
        {
          first = middle + 1;
        }
        else
        {
          last = middle - 1;
        }
      }

      search_result result = {};
      result._was_found = false;
      result._dictionary_index = first;
      return result;
    }

    /// <summary>
    /// Shift everything one position to the right from the index value given.
    /// </summary>
    /// <param name="dictionary_index"></param>
    static void shift_dictionary_right(
      int dictionary_index,
      dictionary_data*& dictionary,
      const unsigned int dictionary_size
    )
    {
      if (dictionary_size == 0)
      {
        return;
      }

      // shift everything in memory a little to the left.
      memmove(
        &dictionary[dictionary_index],                                  // we are moving +1 to the left
        &dictionary[dictionary_index + 1],                                      // we are moving from here.
        (dictionary_size - dictionary_index - 1) * sizeof(dictionary_data)); // we are moving the total number of elements less were we are shifting from.
    }

    /// <summary>
    /// Shift everything one position to the right from the index value given.
    /// </summary>
    /// <param name="value_index"></param>
    void shift_value_right(int value_index)
    {
      if (_number_of_items == 0)
      {
        return;
      }

      delete _values[value_index];

      // shift everything in memory a little to the left.
      memmove(
        &_values[value_index],                                  // we are moving +1 to the left
        &_values[value_index + 1],                                      // we are moving from here.
        (_number_of_items - value_index - 1) * sizeof(TJMember*)); // we are moving the total number of elements less were we are shifting from.
    }

    /// <summary>
    /// Shift everything one position to the left from the index value given.
    /// </summary>
    /// <param name="dictionary_index"></param>
    static void shift_dictionary_left(
      int dictionary_index,
      dictionary_data*& dictionary,
      const unsigned int dictionary_size
    )
    {
      if (dictionary_size == 0)
      {
        return;
      }

      // shift everything in memory a little to the left.
      memmove(
        &dictionary[dictionary_index + 1],                                  // we are moving +1 to the left
        &dictionary[dictionary_index],                                      // we are moving from here.
        (dictionary_size - dictionary_index) * sizeof(dictionary_data)); // we are moving the total number of elements less were we are shifting from.
    }

    // no copies.
    TJDictionary(const TJDictionary&) = delete;
    TJDictionary& operator=(const TJDictionary&) = delete;
    TJDictionary& operator=(TJDictionary&&) = delete;
  };
#endif

  ///////////////////////////////////////
  /// Protected Helper class
  class TJHelper
  {
    friend TJ;
    friend TJMember;
    friend TJValue;
    friend TJValueArray;
    friend TJValueBoolean;
    friend TJValueNumberExponent;
    friend TJValueNull;
    friend TJValueNumberFloat;
    friend TJValueNumberInt;
    friend TJValueObject;
    friend TJValueString;
    friend TJValueComment;
  protected:
    // Function to multiply an unsigned integer by 10 using bit-shifting
    static unsigned long long fast_multiply_by_10(unsigned long long number)
    {
      return (number << 3) + (number << 1);
    }

    /// <summary>
    /// Raise 10 to the power of exponent.
    /// 10^19 is the largest power of 10 that fits in an unsigned long long,
    /// anything larger returns the max unsigned long long rather than silently wrapping around, (or returning 0).
    /// </summary>
    /// <param name="exponent"></param>
    /// <returns></returns>
    static unsigned long long fast_power_of_10(unsigned int exponent)
    {
      if (exponent == 0)
      {
        return 1;
      }
      if (exponent > static_cast<unsigned int>(TJ_MAX_NUMBER_OF_DIGGITS))
      {
        return std::numeric_limits<unsigned long long>::max();
      }

      unsigned long long base = 10;
      for (unsigned int i = 1; i < exponent; ++i)
      {
        base = fast_multiply_by_10(base);
      }
      return base;
    }

    /// <summary>
    /// Raise a number to the power of 16
    /// </summary>
    /// <param name="number"></param>
    /// <param name="exponent"></param>
    /// <returns></returns>
    static unsigned long long fast_power_of_16(unsigned int exponent)
    {
      if (exponent == 0)
      {
        return 1;
      }

      unsigned long long base = 16;
      for (unsigned int i = 1; i < exponent; ++i)
      {
        base = base << 4;
      }
      return base;
    }

    /// <summary>
    /// Get the length of a string.
    /// </summary>
    /// <param name="source"></param>
    /// <returns></returns>
    static unsigned int string_length(const TJCHAR* source)
    {
      if (nullptr == source)
      {
        return 0;
      }

      for (auto i = 0;; ++i)
      {
        if (source[i] == TJ_NULL_TERMINATOR)
        {
          return i;
        }
      }
    }

    /// <summary>
    /// Quickly convert an +ve integer to a string then add -ve if we want.
    /// we also add leading zeros if needed.
    /// </summary>
    /// <param name="number"></param>
    /// <param name="fraction_exponent"></param>
    /// <param name="is_negative"></param>
    /// <param name="length"></param>
    /// <returns></returns>
    static TJCHAR* fast_number_to_string(unsigned long long number, unsigned int fraction_exponent, bool is_negative, unsigned int& length, bool force_positive_sign = false)
    {
      // Work out the exact length needed first; fraction_exponent has no upper limit, so we cannot use a fixed-size buffer:

      //   - the number of digits, (zero is a single digit).
      //   - the number of leading zeros, (if the fraction_exponent is longer than the number).
      //   - the sign, if we need one.
      const unsigned int number_of_digits = number == 0 ? 1 : get_number_of_digits(number);
      const unsigned int number_of_leading_zeros = fraction_exponent > number_of_digits ? fraction_exponent - number_of_digits : 0;
      const unsigned int number_of_signs = (is_negative || force_positive_sign) ? 1 : 0;
      length = number_of_signs + number_of_leading_zeros + number_of_digits;

      TJCHAR* buffer = new TJCHAR[length + 1];
      buffer[length] = TJ_NULL_TERMINATOR;

      // write the digits from the end of the buffer.
      unsigned int position = length;
      for (unsigned int i = 0; i < number_of_digits; ++i)
      {
        buffer[--position] = static_cast<TJCHAR>('0' + static_cast<int>(number % 10));
        number /= 10;
      }

      // then the leading zeros, if any.
      while (position > number_of_signs)
      {
        buffer[--position] = '0';
      }

      // and finally the sign
      if (is_negative)
      {
        buffer[0] = '-';
      }
      else if (force_positive_sign)
      {
        buffer[0] = '+';
      }
      return buffer;
    }

    static TJCHAR* fast_number_to_string(unsigned long long number, unsigned int fraction_exponent, bool is_negative, bool force_positive_sign = false)
    {
      unsigned int ignore = 0;
      return fast_number_to_string(number, fraction_exponent, is_negative, ignore, force_positive_sign);
    }

    /// <summary>
    /// 'join' a whole number together with a fraction
    /// If the number is -12.0045 then
    ///   - the number is 12
    ///   - the fraction is 45
    ///   - the exponent is 4
    ///   - and it is negative.
    /// </summary>
    /// <param name="number">The number we are creating</param>
    /// <param name="fraction">The whole number part of the fraction</param>
    /// <param name="fraction_exponent">The length of the fraction, needed for leading zeros.</param>
    /// <param name="is_negative">If the number is negative or not.</param>
    /// <returns></returns>
    static TJCHAR* fast_number_and_fraction_to_string(unsigned long long number, unsigned long long fraction, unsigned int fraction_exponent, bool is_negative)
    {
      // format the number and fraction separately
      unsigned int length_of_number, length_of_fraction;

      // the number has negative sign in front.
      auto string_number = fast_number_to_string(number, 0, is_negative, length_of_number);

      // the fraction does not have a negative sign
      auto string_fraction = fast_number_to_string(fraction, fraction_exponent, false, length_of_fraction);

      // calculate the total length, we add +1 for the '.' and +1 for the null terminator
      int total_length = length_of_number + length_of_fraction + 1 + 1;
      int final_string_pos = 0;

      // recreate the final string
      TJCHAR* final_string = new TJCHAR[total_length];
      if (!add_string_to_string(string_number, final_string, final_string_pos, total_length) ||
        !add_char_to_string('.', final_string, final_string_pos, total_length) ||
        !add_string_to_string(string_fraction, final_string, final_string_pos, total_length))
      {
        delete[] final_string;
        final_string = nullptr;
      }

      // cleanup the number and fraction.
      delete[] string_number;
      delete[] string_fraction;
      return final_string;
    }

    /// <summary>
    /// 'join' a whole number together with a fraction and add the exponent as well if needed.
    /// If the number is -12.0045e+12 then
    ///   - the number is 12
    ///   - the fraction is 45
    ///   - the fraction_exponent is 4
    ///   - the exponent is 12
    ///   - and the number is negative.
    /// </summary>
    /// <param name="number"></param>
    /// <param name="fraction"></param>
    /// <param name="fraction_exponent"></param>
    /// <param name="exponent"></param>
    /// <param name="is_negative"></param>
    /// <returns></returns>
    static TJCHAR* fast_number_fraction_and_exponent_to_string(unsigned long long number, unsigned long long fraction, unsigned int fraction_exponent, int exponent, bool is_negative)
    {
      // format the number and fraction separately
      unsigned int length_of_number = 0, length_of_fraction = 0, length_of_exponent = 0;

      // the number has negative sign in front.
      auto string_number = fast_number_to_string(number, 0, is_negative, length_of_number);

      // the fraction does not have a negative sign
      TJCHAR* string_fraction = nullptr;
      if (fraction > 0)
      {
        string_fraction = fast_number_to_string(fraction, fraction_exponent, false, length_of_fraction);
      }

      // the fraction does not have a negative sign
      TJCHAR* string_exponent = nullptr;
      if (exponent < 0)
      {
        string_exponent = fast_number_to_string(-1 * exponent, 0, true, length_of_exponent);
      }
      else
      {
        string_exponent = fast_number_to_string(exponent, 0, false, length_of_exponent, true);
      }

      // calculate the total length, 
      //   - +1 for the '.' (if needed)
      //   - +1 for the null terminator
      //   - +1 for the 'e' (if needed)
      int total_length = length_of_number + length_of_fraction + length_of_exponent + 1 + 1 + 1;
      int final_string_pos = 0;

      // recreate the final string
      TJCHAR* final_string = new TJCHAR[total_length];
      bool success = add_string_to_string(string_number, final_string, final_string_pos, total_length);
      if (success && nullptr != string_fraction)
      {
        success = add_char_to_string('.', final_string, final_string_pos, total_length) &&
          add_string_to_string(string_fraction, final_string, final_string_pos, total_length);
      }
      if (success && nullptr != string_exponent)
      {
        success = add_char_to_string('e', final_string, final_string_pos, total_length) &&
          add_string_to_string(string_exponent, final_string, final_string_pos, total_length);
      }

      if (!success)
      {
        delete[] final_string;
        final_string = nullptr;
      }

      // cleanup the number and fraction.
      delete[] string_number;
      delete[] string_fraction;
      delete[] string_exponent;
      return final_string;
    }

    /// <summary>
    /// Try and convert a hex string to a number.
    /// If the number returned is -1 then we can assume an error.
    /// This method does not allow, (or expect), 0x at the begining
    /// and does not case about a leading 0
    /// If you pas 123 then we will assume that it is hex and return 291
    /// If you pass 0123 then we will still return 291
    /// </summary>
    /// <param name="source"></param>
    /// <returns></returns>
    static long long fast_hex_to_decimal(const TJCHAR* source)
    {
      long long decimal = 0ll;
      auto length = string_length(source);
      auto power = 0;
      for (int i = length - 1; i >= 0; --i)
      {
        unsigned int number = 0;
        switch (source[i])
        {
        case '0':
          number = 0;
          break;

        case '1':
          number = 1;
          break;

        case '2':
          number = 2;
          break;

        case '3':
          number = 3;
          break;

        case '4':
          number = 4;
          break;

        case '5':
          number = 5;
          break;

        case '6':
          number = 6;
          break;

        case '7':
          number = 7;
          break;

        case '8':
          number = 8;
          break;

        case '9':
          number = 9;
          break;

        case 'A':
        case 'a':
          number = 10;
          break;

        case 'B':
        case 'b':
          number = 11;
          break;

        case 'C':
        case 'c':
          number = 12;
          break;

        case 'D':
        case 'd':
          number = 13;
          break;

        case 'E':
        case 'e':
          number = 14;
          break;

        case 'F':
        case 'f':
          number = 15;
          break;

        default:
          // this number is not an ex
          return -1;
        }
        if (number > 0)
        {
          decimal = decimal + (number * fast_power_of_16(power));
        }
        power++;
      }
      return decimal;
    }

    /// <summary>
    /// Copy the source string to the destination string
    /// </summary>
    /// <param name="source"></param>
    /// <param name="destination"></param>
    /// <param name="max_length"></param>
    /// <returns></returns>
    static void copy_string(const TJCHAR* source, TJCHAR* destination, unsigned int max_length)
    {
      if (nullptr == source)
      {
        if (destination != nullptr && max_length >= 1)
        {
          destination[0] = TJ_NULL_TERMINATOR;
        }
        return;
      }
      for (unsigned int i = 0;; ++i)
      {
        if (source[i] == TJ_NULL_TERMINATOR)
        {
          destination[i] = TJ_NULL_TERMINATOR;
          return;
        }
        if (i > max_length)
        {
          return;
        }
        if (i == max_length)
        {
          // the caller must leave space for the null terminator
          // so we assume that the actual buffer size if max_length+1
          destination[i] = TJ_NULL_TERMINATOR;
          return;
        }
        destination[i] = source[i];
      }
    }


    /// <summary>
    /// Custom case compare that probably will not work with
    /// locals and so on.
    /// </summary>
    /// <param name="s1"></param>
    /// <param name="s2"></param>
    /// <returns></returns>
    static int case_compare(const TJCHAR* s1, const TJCHAR* s2, bool case_sensitive)
    {
      if (true == case_sensitive)
      {
        while (*s1 == *s2)
        {
          if (*s1++ == TJ_NULL_TERMINATOR)
          {
            return 0;
          }
          ++s2;
        }
        return (*s1 < *s2) ? -1 : 1;
      }

      while (tolower(static_cast<unsigned char>(*s1)) == tolower(static_cast<unsigned char>(*s2)))
      {
        if (*s1++ == TJ_NULL_TERMINATOR)
        {
          return 0;
        }
        ++s2;
      }
      return tolower(static_cast<unsigned char>(*s1)) - tolower(static_cast<unsigned char>(*s2));
    }

    /// <summary>
    /// Compare if 2 strings are the same
    /// </summary>
    /// <param name="lhs"></param>
    /// <param name="rhs"></param>
    /// <returns></returns>
    static bool are_same(const TJCHAR* lhs, const TJCHAR* rhs, bool case_sensitive)
    {
      if (nullptr == lhs && nullptr == rhs)
      {
        return true;
      }
      else if (nullptr == lhs || nullptr == rhs)
      {
        return false;
      }
      return case_compare(lhs, rhs, case_sensitive) == 0;
    }

    static bool starts_with(const TJCHAR* source, const TJCHAR* prefix)
    {
      if (source == nullptr || prefix == nullptr) return false;
      for (unsigned int i = 0; prefix[i] != TJ_NULL_TERMINATOR; ++i)
      {
        if (source[i] != prefix[i]) return false;
      }
      return true;
    }

    static bool is_hex(TJCHAR c)
    {
      return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }

    static bool is_id_start(TJCHAR c)
    {
      return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$';
    }

    static bool is_id_part(TJCHAR c)
    {
      return is_id_start(c) || (c >= '0' && c <= '9');
    }

    static bool is_json5_whitespace(TJCHAR c)
    {
      switch (c)
      {
      case ' ': case '\t': case '\n': case '\r': case '\v': case '\f':
        return true;
      case static_cast<TJCHAR>(0x00A0): // Non-breaking space
      case static_cast<TJCHAR>(0x2028): // Line separator
      case static_cast<TJCHAR>(0x2029): // Paragraph separator
      case static_cast<TJCHAR>(0xFEFF): // Byte order mark
        return true;
      default:
        return false;
      }
    }

    static void free_members(TJDICTIONARY* members)
    {
      if (members == nullptr)
      {
        return;
      }
#if TJ_INCLUDE_STDVECTOR == 1
      for (auto var : *members)
      {
        delete var;
      }
#endif
      delete members;
      members = nullptr;
    }

    static void free_values(TJLIST* values)
    {
      if (values == nullptr)
      {
        return;
      }

#if TJ_INCLUDE_STDVECTOR == 1
      for (auto var : *values)
      {
        delete var;
      }
#endif
      delete values;
      values = nullptr;
    }

    /// <summary>
    /// Fast(ish) Calculate the number of digits in a whole unsigned number.
    /// </summary>
    /// <param name="number"></param>
    /// <returns></returns>
    static unsigned int get_number_of_digits(const unsigned long long& number)
    {
      if (number == 0)
      {
        return 0ull;
      }
      if (number >= 10000000000000000000ull)
      {
        // 10^19 is the largest power of 10 that fits in an unsigned long long
        // so we cannot multiply by 10 again without wrapping around.
        return 20;
      }
      unsigned int digit = 0;
      for (unsigned long long i = 0; i <= number; ++digit)
      {
        //  multiply by 10
        i = i == 0 ? 10 : (i << 3) + (i << 1);
      }
      return digit;
    }

    /// <summary>
    /// Increase the size of a string to make space.
    /// </summary>
    /// <param name="source"></param>
    /// <param name="current_length"></param>
    /// <param name="needed_length">How much we should grow at least by</param>
    /// <returns>The new max length of the string, or 0 if we reached the limit</returns>
    static unsigned int resize_string(TJCHAR*& source, unsigned int current_length, const unsigned int needed_length)
    {
      //  create the new string
      if (source == nullptr)
      {
        auto grow_by = needed_length > TJ_DEFAULT_STRING_READ_SIZE ? needed_length : TJ_DEFAULT_STRING_READ_SIZE;
        TJCHAR* new_string = new TJCHAR[grow_by];
        memset(new_string, TJ_NULL_TERMINATOR, sizeof(TJCHAR) * grow_by);
        source = new_string;
        return grow_by;
      }

      if (current_length >= TJ_DEFAULT_STRING_MAX_READ_SIZE)
      {
        // we have reached the limit
        // we simply cannot go further and we do not want to risk further corruption.
        return 0;
      }

      unsigned int resize_length = current_length << 1;
      if (resize_length < needed_length)
      {
        resize_length = needed_length + TJ_DEFAULT_STRING_READ_SIZE;
      }

      if (resize_length > TJ_DEFAULT_STRING_MAX_READ_SIZE)
      {
        resize_length = TJ_DEFAULT_STRING_MAX_READ_SIZE;
      }

      // if even after all this we are still less than what we need, then we failed.
      if (resize_length < needed_length)
      {
        return 0;
      }

      // create the new array.
      TJCHAR* new_string = new TJCHAR[resize_length];
      memmove(new_string, source, current_length * sizeof(TJCHAR));
      memset(new_string + current_length, TJ_NULL_TERMINATOR, sizeof(TJCHAR) * (resize_length - current_length));
      delete[] source;
      source = new_string;
      return resize_length;
    }

    /// <summary>
    /// As the name implies, we will add a single character to an existing string.
    /// </summary>
    /// <param name="char_to_add"></param>
    /// <param name="buffer"></param>
    /// <param name="buffer_pos"></param>
    /// <param name="buffer_max_length"></param>
    /// <returns>True if the character was added, false otherwise (e.g. limit reached)</returns>
    static bool add_char_to_string(const TJCHAR char_to_add, TJCHAR*& buffer, int& buffer_pos, int& buffer_max_length)
    {
      if (buffer_pos + 1 >= buffer_max_length)
      {
        buffer_max_length = resize_string(buffer, buffer_max_length, 1);
        if (buffer_max_length == 0)
        {
          return false;
        }
      }
      buffer[buffer_pos] = char_to_add;
      buffer[buffer_pos + 1] = TJ_NULL_TERMINATOR;
      ++buffer_pos;
      return true;
    }

    /// <summary>
    /// Add a string to the buffer string.
    /// </summary>
    /// <param name="string_to_add"></param>
    /// <param name="buffer"></param>
    /// <param name="buffer_pos"></param>
    /// <param name="buffer_max_length"></param>
    /// <returns>True if the string was added, false otherwise (e.g. limit reached)</returns>
    static bool add_string_to_string(const TJCHAR* string_to_add, TJCHAR*& buffer, int& buffer_pos, int& buffer_max_length)
    {
      if (nullptr == string_to_add)
      {
        return true;
      }

      // what we want to add
      auto length = static_cast<int>(string_length(string_to_add));
      int total_length = static_cast<int>(length + 1);//  we need one extra for the null char
      if (buffer_pos + total_length >= buffer_max_length)
      {
        buffer_max_length = resize_string(buffer, buffer_max_length, buffer_pos + total_length);
        if (buffer_max_length == 0)
        {
          return false;
        }
      }
      memcpy(buffer + buffer_pos, string_to_add, length * sizeof(TJCHAR));
      buffer[buffer_pos + length] = TJ_NULL_TERMINATOR;
      buffer_pos += length;
      return true;
    }

    static bool try_add_char_to_string_after_escape(const TJCHAR*& source, TJCHAR*& result, int& result_pos, int& result_max_length, TJCHAR quote_char, const parse_options& options)
    {
      const auto& next_char = *(source + 1);
      if (next_char == TJ_NULL_TERMINATOR)
      {
        return false;
      }

      // JSON5: Line continuation
      if (options.specification == parse_options::json5_1_0_0)
      {
        if (next_char == TJ_ESCAPE_LINE_FEED)
        {
          source++;
          return true;
        }
        if (next_char == TJ_ESCAPE_CARRIAGE_RETURN)
        {
          source++;
          if (*(source + 1) == TJ_ESCAPE_LINE_FEED)
          {
            source++;
          }
          return true;
        }
      }

      // as per RFC8259
      switch (next_char)
      {
      case TJ_ESCAPE_QUOTATION:       // "    quotation mark  U+0022
      case TJ_ESCAPE_SOLIDUS:         // /    solidus         U+002F 
      case TJ_ESCAPE_REVERSE_SOLIDUS: // \    reverse solidus U+005C
        // skip the escpape and keep the character
        source++;
        return add_char_to_string(next_char, result, result_pos, result_max_length);

      case TJ_ESCAPE_SINGLE_QUOTATION:// "    single quotation mark  U+0027
        // Only allow \' escaping if we started with a single quote OR if we are in json5
        if (quote_char == TJ_ESCAPE_SINGLE_QUOTATION || options.specification == parse_options::json5_1_0_0)
        {
          source++;
          return add_char_to_string(next_char, result, result_pos, result_max_length);
        }
        return false; // Invalid escape in double-quoted string

      case'f':  // f    form feed       U+000C
        source++;
        return add_char_to_string(TJ_ESCAPE_FORM_FEED, result, result_pos, result_max_length);

      case 'b': // b    backspace       U+0008
        source++;
        return add_char_to_string(TJ_ESCAPE_BACKSPACE, result, result_pos, result_max_length);

      case 'n': // n    line feed       U+000A
        source++;
        return add_char_to_string(TJ_ESCAPE_LINE_FEED, result, result_pos, result_max_length);

      case 'r': // r    carriage return U+000D
        source++;
        return add_char_to_string(TJ_ESCAPE_CARRIAGE_RETURN, result, result_pos, result_max_length);

      case 't': // t    tab             U+0009
        source++;
        return add_char_to_string(TJ_ESCAPE_TAB, result, result_pos, result_max_length);

      case 'v': // v    vertical tab    U+000B
        if (options.specification == parse_options::json5_1_0_0)
        {
          source++;
          return add_char_to_string(static_cast<TJCHAR>(0x0B), result, result_pos, result_max_length);
        }
        break;

      case '0': // \0   null            U+0000
        if (options.specification == parse_options::json5_1_0_0)
        {
          const auto& after_null = *(source + 2);
          if (after_null < '0' || after_null > '9')
          {
            source++;
            return add_char_to_string(static_cast<TJCHAR>(0x00), result, result_pos, result_max_length);
          }
        }
        break;

      case 'x': // \xHH hex escape
        if (options.specification == parse_options::json5_1_0_0)
        {
          TJCHAR hex[3] = { *(source + 2), *(source + 3), TJ_NULL_TERMINATOR };
          if (hex[0] != TJ_NULL_TERMINATOR && hex[1] != TJ_NULL_TERMINATOR)
          {
            bool is_hex = true;
            for (int i = 0; i < 2; ++i)
            {
              bool char_is_hex = (hex[i] >= '0' && hex[i] <= '9') || (hex[i] >= 'a' && hex[i] <= 'f') || (hex[i] >= 'A' && hex[i] <= 'F');
              if (!char_is_hex)
              {
                is_hex = false;
                break;
              }
            }
            if (is_hex)
            {
              auto decimal = fast_hex_to_decimal(hex);
              if (decimal >= 0)
              {
                source += 3;
                return add_char_to_string(static_cast<TJCHAR>(decimal), result, result_pos, result_max_length);
              }
            }
          }
        }
        break;

      case 'u': // /uxxxx escape
      {
        // this is the worse case scenario .. we now have to try read the next 4 characters
        // U+0000 through U+FFFF
        if (options.specification == parse_options::json5_1_0_0 && *(source + 2) == '{')
        {
          source += 2; // skip 'u' and '{'
          source++; // move to first hex digit
          const TJCHAR* start = source;
          while (*source != '}' && *source != TJ_NULL_TERMINATOR)
          {
            source++;
          }
          if (*source == '}')
          {
            int len = static_cast<int>(source - start);
            TJCHAR* hex_buf = new TJCHAR[len + 1];
            memcpy(hex_buf, start, len * sizeof(TJCHAR));
            hex_buf[len] = TJ_NULL_TERMINATOR;
            auto decimal = fast_hex_to_decimal(hex_buf);
            delete[] hex_buf;
            if (decimal >= 0)
            {
              return add_unicode_to_string(static_cast<int>(decimal), result, result_pos, result_max_length);
            }
          }
          return false;
        }

        // standard \uHHHH
        TJCHAR hex[5] = { *(source + 2), *(source + 3), *(source + 4), *(source + 5), TJ_NULL_TERMINATOR };
        for (int i = 0; i < 4; ++i)
        {
          if (hex[i] == TJ_NULL_TERMINATOR) return false;
          bool char_is_hex = (hex[i] >= '0' && hex[i] <= '9') || (hex[i] >= 'a' && hex[i] <= 'f') || (hex[i] >= 'A' && hex[i] <= 'F');
          if (!char_is_hex) return false;
        }
        auto decimal = fast_hex_to_decimal(hex);
        if (decimal >= 0)
        {
          source += 5;
          return add_unicode_to_string(static_cast<int>(decimal), result, result_pos, result_max_length);
        }
        return false;
      }
      default:
        if (options.specification == parse_options::json5_1_0_0)
        {
          // JSON5 allows identity escapes for any character EXCEPT non-zero digits (1-9) to avoid octal confusion.
          if (next_char < '1' || next_char > '9')
          {
            source++;
            return add_char_to_string(next_char, result, result_pos, result_max_length);
          }
        }
        break;
      }

      return false;
    }

    static bool add_unicode_to_string(int decimal, TJCHAR*& result, int& result_pos, int& result_max_length)
    {
#if TJ_USE_CHAR == 1
      if (decimal <= 0x7F)
      {
        // 1-byte UTF-8 (ASCII)
        if (!add_char_to_string(static_cast<char>(decimal), result, result_pos, result_max_length))
        {
          return false;
        }
      }
      else if (decimal <= 0x7FF)
      {
        // 2-byte UTF-8
        if (!add_char_to_string(static_cast<char>(0xC0 | (decimal >> 6)), result, result_pos, result_max_length) ||
          !add_char_to_string(static_cast<char>(0x80 | (decimal & 0x3F)), result, result_pos, result_max_length))
        {
          return false;
        }
      }
      else if (decimal <= 0xFFFF)
      {
        // 3-byte UTF-8
        if (!add_char_to_string(static_cast<char>(0xE0 | (decimal >> 12)), result, result_pos, result_max_length) ||
          !add_char_to_string(static_cast<char>(0x80 | ((decimal >> 6) & 0x3F)), result, result_pos, result_max_length) ||
          !add_char_to_string(static_cast<char>(0x80 | (decimal & 0x3F)), result, result_pos, result_max_length))
        {
          return false;
        }
      }
      else if (decimal <= 0x10FFFF)
      {
        // 4-byte UTF-8
        if (!add_char_to_string(static_cast<char>(0xF0 | (decimal >> 18)), result, result_pos, result_max_length) ||
          !add_char_to_string(static_cast<char>(0x80 | ((decimal >> 12) & 0x3F)), result, result_pos, result_max_length) ||
          !add_char_to_string(static_cast<char>(0x80 | ((decimal >> 6) & 0x3F)), result, result_pos, result_max_length) ||
          !add_char_to_string(static_cast<char>(0x80 | (decimal & 0x3F)), result, result_pos, result_max_length))
        {
          return false;
        }
      }
      else
      {
        return false;
      }
#else
      if (!add_char_to_string(static_cast<TJCHAR>(decimal), result, result_pos, result_max_length))
      {
        return false;
      }
#endif
      return true;
    }

    static TJValue* try_continue_read_comment(const TJCHAR*& p, ParseResult& parse_result)
    {
      if (parse_result.options().specification != parse_options::json5_1_0_0)
      {
        parse_result.assign_exception_message(p, TJCHARPREFIX("Comments are only allowed in json5_1_0_0 specification."));
        return nullptr;
      }

      int result_pos = 0;
      int result_max_length = 0;
      TJCHAR* result = nullptr;

      // Add the first '/'
      if (!add_char_to_string('/', result, result_pos, result_max_length))
      {
        return nullptr;
      }

      p++;
      if (*p == '/')
      {
        // Single line comment
        while (*p != TJ_NULL_TERMINATOR && *p != TJ_ESCAPE_LINE_FEED && *p != TJ_ESCAPE_CARRIAGE_RETURN)
        {
          if (!add_char_to_string(*p, result, result_pos, result_max_length))
          {
            delete[] result;
            return nullptr;
          }
          p++;
        }
        // No need to skip the newline, the caller's skip_space will handle it if needed
      }
      else if (*p == '*')
      {
        // Multi-line comment
        if (!add_char_to_string('*', result, result_pos, result_max_length))
        {
          delete[] result;
          return nullptr;
        }
        p++;
        bool closed = false;
        while (*p != TJ_NULL_TERMINATOR)
        {
          if (*p == '*' && *(p + 1) == '/')
          {
            if (!add_char_to_string('*', result, result_pos, result_max_length) ||
                !add_char_to_string('/', result, result_pos, result_max_length))
            {
              delete[] result;
              return nullptr;
            }
            p += 2;
            closed = true;
            break;
          }
          if (!add_char_to_string(*p, result, result_pos, result_max_length))
          {
            delete[] result;
            return nullptr;
          }
          p++;
        }

        if (!closed)
        {
          delete[] result;
          parse_result.assign_exception_message(p, "Multi-line comment was not closed.");
          return nullptr;
        }
      }
      else
      {
        delete[] result;
        parse_result.assign_exception_message(p, "Invalid comment start.");
        return nullptr;
      }

      if (!add_char_to_string(TJ_NULL_TERMINATOR, result, result_pos, result_max_length))
      {
        delete[] result;
        return nullptr;
      }

      return TJValueComment::move(result, parse_result.options());
    }

    static TJCHAR* try_continue_read_string(const TJCHAR*& p, ParseResult& parse_result, TJCHAR quote_char)
    {
      int result_pos = 0;
      int result_max_length = 0;
      TJCHAR* result = nullptr;
      while (*p != TJ_NULL_TERMINATOR)
      {
        if (*p == quote_char)
        {
          p++;

          // Allocate memory for the result string
          // Null-terminate the string
          if (!add_char_to_string(TJ_NULL_TERMINATOR, result, result_pos, result_max_length))
          {
            delete[] result;
            parse_result.assign_exception_message(p, "Maximum JSON string read size exceeded.");
            return nullptr;
          }
          return result;
        }

        switch (*p)
        {
        TJ_CASE_SPACE
          //  only read if we started.
          switch (*p)
          {
          case TJ_ESCAPE_LINE_FEED:       // % x6E / ; n    line feed       U + 000A
          case TJ_ESCAPE_CARRIAGE_RETURN: // % x72 / ; r    carriage return U + 000D
            if (parse_result.options().specification != parse_options::json5_1_0_0)
            {
              // ERROR: invalid character inside the string.
              delete[] result;
              parse_result.assign_exception_message(p, "Invalid character inside the string.");
              return nullptr;
            }
            break;
          case  TJ_ESCAPE_TAB:            // % x74 / ; t    tab             U + 0009
            // ERROR: invalid character inside the string.
            delete[] result;
            parse_result.assign_exception_message(p, "Invalid character inside the string.");
            return nullptr;
          }
          add_char_to_string(*p, result, result_pos, result_max_length);
          p++;
          break;

        TJ_CASE_MAYBE_ESCAPE
          if (!try_add_char_to_string_after_escape(p, result, result_pos, result_max_length, quote_char, parse_result.options()))
          {
            delete[] result;
            if (result_max_length == 0)
            {
              parse_result.assign_exception_message(p, "Maximum JSON string read size exceeded.");
            }
            else
            {
              // ERROR: invalid/unknown character after single reverse solidus.
              parse_result.assign_exception_message(p, "Invalid/unknown character after single reverse solidus.");
            }
            return nullptr;
          }
          p++;
          break;

        case TJ_ESCAPE_SOLIDUS:         // % x2F / ; /    solidus         U + 002F
          // solidus can be escaped ... and not escaped...
          // this is a case where it is not escaped.
          if (!add_char_to_string(*p, result, result_pos, result_max_length))
          {
            delete[] result;
            parse_result.assign_exception_message(p, "Maximum JSON string read size exceeded.");
            return nullptr;
          }
          p++;
          break;

        case TJ_ESCAPE_BACKSPACE:       // % x62 / ; b    backspace       U + 0008
        case TJ_ESCAPE_FORM_FEED:       // % x66 / ; f    form feed       U + 000C
          delete[] result;
          // ERROR: invalid character inside the string.
          parse_result.assign_exception_message(p, "Invalid character inside the string..");
          return nullptr;

        default:
          // we are still in the string, then we are good.
          if (!add_char_to_string(*p, result, result_pos, result_max_length))
          {
            delete[] result;
            parse_result.assign_exception_message(p, "Maximum JSON string read size exceeded.");
            return nullptr;
          }
          p++;
          break;
        }
      }

      // // ERROR: we could not close the object.
      delete[] result;
      parse_result.assign_exception_message(p, "We could not close the string.");
      return nullptr;
    }

    static bool try_skip_colon(const TJCHAR*& p)
    {
      while (*p != TJ_NULL_TERMINATOR)
      {
        switch (*p)
        {
          TJ_CASE_SPACE
            p++;
          break;

          TJ_CASE_COLON
            p++;
          return true;

        default:
          // ERROR: could not find the expected colon
          return false;
        }
      }

      // ERROR: This should never be reached, unless the string does not contain a '\0'
      return false;
    }

    static TJValue* try_continue_read_true(const TJCHAR*& p, ParseResult& parse_result)
    {
      if (*(p) != 'r')
      {
        return nullptr;
      }
      if (*(p + 1) != 'u')
      {
        return nullptr;
      }
      if (*(p + 2) != 'e')
      {
        return nullptr;
      }

      p += 3;

      // all good.
      return new TJValueBoolean(true, parse_result.options());
    }

    static TJValue* try_continue_read_false(const TJCHAR*& p, ParseResult& parse_result)
    {
      if (*(p) != 'a')
      {
        return nullptr;
      }
      if (*(p + 1) != 'l')
      {
        return nullptr;
      }
      if (*(p + 2) != 's')
      {
        return nullptr;
      }
      if (*(p + 3) != 'e')
      {
        return nullptr;
      }

      p += 4;

      // all good.
      return new TJValueBoolean(false, parse_result.options());
    }

    static TJValue* try_continue_read_null(const TJCHAR*& p, ParseResult& parse_result)
    {
      if (*(p) != 'u')
      {
        return nullptr;
      }
      if (*(p + 1) != 'l')
      {
        return nullptr;
      }
      if (*(p + 2) != 'l')
      {
        return nullptr;
      }

      p += 3;

      // all good.
      return new TJValueNull(parse_result.options());
    }

    static TJValue* try_create_number_from_float(long double value, const parse_options& options = {})
    {
      auto is_negative = false;
      if (value < 0)
      {
        value = std::abs(value);
        is_negative = true;
      }

      unsigned long long whole = 0;
      unsigned long long fraction = 0;
      unsigned int decimal_digits = 0;
      split_float(value, whole, fraction, decimal_digits);
      if (fraction == 0)
      {
        const auto signed_whole = static_cast<long long>(whole);
        return new TJValueNumberInt(is_negative ? -1 * signed_whole : signed_whole, options);
      }
      return new TJValueNumberFloat(whole, fraction, decimal_digits, is_negative, options);
    }

    /// <summary>
    /// Split a float into its whole number, rounded fraction, and fraction exponent.
    /// </summary>
    static void split_float(long double value, unsigned long long& whole, unsigned long long& fraction, unsigned int& fraction_exponent)
    {
      value = std::abs(value);
      long double int_part;
      const long double initial_frac = std::modf(value, &int_part);
      const unsigned long long base_whole = static_cast<unsigned long long>(int_part);

      if (initial_frac == 0.0L)
      {
        whole = base_whole;
        fraction = 0;
        fraction_exponent = 0;
        return;
      }

      const double as_double = static_cast<double>(value);
      const bool match_double = (static_cast<long double>(as_double) == value);
      const unsigned int max_digits = static_cast<unsigned int>(TJ_MAX_NUMBER_OF_DIGGITS);

      unsigned long long scale_ull = 10;
      unsigned long long best_whole = base_whole;
      unsigned long long best_fraction = 0;
      unsigned int best_digits = 0;

      for (unsigned int d = 1; d <= max_digits; ++d)
      {
        const long double scale_ld = static_cast<long double>(scale_ull);
        unsigned long long cand_whole = base_whole;
        unsigned long long cand_frac = static_cast<unsigned long long>(std::round(initial_frac * scale_ld));
        if (cand_frac >= scale_ull)
        {
          cand_whole += 1;
          cand_frac -= scale_ull;
        }

        best_whole = cand_whole;
        best_fraction = cand_frac;
        best_digits = d;

        bool matched = false;
        if (match_double)
        {
          const double scale_d = static_cast<double>(scale_ull);
          double cand_d;
          if (cand_whole <= (std::numeric_limits<unsigned long long>::max() - cand_frac) / scale_ull)
          {
            const unsigned long long total = cand_whole * scale_ull + cand_frac;
            if (total <= (1ULL << 53))
            {
              cand_d = static_cast<double>(total) / scale_d;
            }
            else
            {
              cand_d = static_cast<double>(cand_whole) + static_cast<double>(cand_frac) / scale_d;
            }
          }
          else
          {
            cand_d = static_cast<double>(cand_whole) + static_cast<double>(cand_frac) / scale_d;
          }
          matched = (cand_d == as_double);
        }
        else
        {
          long double cand_ld;
          if (cand_whole <= (std::numeric_limits<unsigned long long>::max() - cand_frac) / scale_ull)
          {
            cand_ld = static_cast<long double>(cand_whole * scale_ull + cand_frac) / scale_ld;
          }
          else
          {
            cand_ld = static_cast<long double>(cand_whole) + static_cast<long double>(cand_frac) / scale_ld;
          }
          matched = (cand_ld == value);
        }

        if (matched)
        {
          break;
        }

        if (d < max_digits)
        {
          scale_ull = fast_multiply_by_10(scale_ull);
        }
      }

      while (best_fraction != 0 && best_digits > 0 && best_fraction % 10 == 0)
      {
        best_fraction /= 10;
        --best_digits;
      }
      if (best_fraction == 0)
      {
        best_digits = 0;
      }

      whole = best_whole;
      fraction = best_fraction;
      fraction_exponent = best_digits;
    }

    static TJValue* try_create_number_from_parts_no_exponent(const bool& is_negative, const unsigned long long& unsigned_whole_number, const unsigned long long& unsigned_fraction, const unsigned int fraction_exponent, const parse_options& options = {})
    {
      if (unsigned_fraction == 0)
      {
        // zero is a positive number
        return new TJValueNumberInt(unsigned_whole_number, unsigned_whole_number == 0 ? false : is_negative, options);
      }
      return new TJValueNumberFloat(unsigned_whole_number, unsigned_fraction, fraction_exponent, is_negative, options);
    }

    static unsigned long long shift_number_left(const unsigned long long source, const unsigned int exponent)
    {
      if (exponent == 0)
      {
        return source;
      }
      const auto muliplier = fast_power_of_10(exponent);
      return source * muliplier;
    }

    static unsigned long long shift_number_right(const unsigned long long source, const unsigned int exponent, unsigned long long& shifted_source)
    {
      const auto divider = fast_power_of_10(exponent);
      auto new_source = static_cast<unsigned long long>(source / divider);
      shifted_source = source - new_source * divider;
      return new_source;
    }

    static unsigned long long shift_fraction_left(const unsigned long long& fraction, const unsigned int fraction_exponent, const unsigned int exponent, unsigned long long& shifted_fraction, unsigned int& shitfed_unsigned_fraction_exponent)
    {
      if (exponent > fraction_exponent)
      {
        // we are moving more to the left than we have fractions
        // so we just need to move the extra fraction
        shifted_fraction = 0;
        shitfed_unsigned_fraction_exponent = 0;
        return shift_number_left(fraction, exponent - fraction_exponent);
      }

      if (exponent == fraction_exponent)
      {
        // no shifting needed the number is already what we need.
        shifted_fraction = 0;
        shitfed_unsigned_fraction_exponent = 0;
        return fraction;
      }

      shitfed_unsigned_fraction_exponent = fraction_exponent - exponent;

      // we know that the fraction_exponent is bigger than the exponent.
      // so we are not shifting the whole way but we have to be careful as the
      // len of the fraction might actually be less than the fraction because of leading 0s
      // for example 0.0012 and 0.12 have a len of 2 but a fraction_exponent of 2 and 4
      // the length can never be more than the fraction exponent.
      const auto& fraction_length = get_number_of_digits(fraction);

      if (fraction_length == fraction_exponent)
      {
        const auto& divider = fast_power_of_10(shitfed_unsigned_fraction_exponent);
        const auto& shifted_unsigned_fraction = static_cast<unsigned long long>(fraction / divider);
        shifted_fraction = fraction - static_cast<unsigned long long>(shifted_unsigned_fraction * divider);
        return shifted_unsigned_fraction;
      }

      if (fraction_exponent - fraction_length <= 0)
      {
        // the number is 0.0012 and we want to shift 2 or less
        // so the new faction is 0.12 and the return number is zero
        shifted_fraction = fraction;
        return 0ll;
      }

      // the number is 0.0123 and we want to shift 3
      //   the retrun number is 12, (0123 shifted leftx3)
      //   the return fraction is 3, (0123 shifted leftx3 - 12)
      //   the return fraction_exponent is 1, (0123 shifted leftx3 - 12)
      // The number of leading zeros, (that we have to ignore), is the fraction_exponent - fraction_length
      const auto& leading_zeros = fraction_exponent - fraction_length;
      if (leading_zeros >= exponent)
      {
        // we have more leading zeros than the number of exponents we are trying to shift.
        // so the fraction remains the same and the shitfed_unsigned_fraction_exponent has already been updated.
        shifted_fraction = fraction;
        return 0ll;
      }

      auto divider = fast_power_of_10(shitfed_unsigned_fraction_exponent);
      const auto& shifted_unsigned_fraction = static_cast<unsigned long long>(fraction / divider);
      shifted_fraction = fraction - static_cast<unsigned long long>(shifted_unsigned_fraction * divider);
      return shifted_unsigned_fraction;
    }

    /// <summary>
    /// Create an exponent number with a single digit whole number, for example 123.45e+6 becomes 1.2345e+8
    /// and 0.0012e+6 becomes 1.2e+3
    /// If the fraction would need more than TJ_MAX_NUMBER_OF_DIGGITS digits then it is truncated
    /// rather than overflowing
    /// </summary>
    /// <param name="is_negative"></param>
    /// <param name="unsigned_whole_number"></param>
    /// <param name="unsigned_fraction"></param>
    /// <param name="fraction_exponent"></param>
    /// <param name="exponent">The signed exponent</param>
    /// <param name="options"></param>
    /// <returns></returns>
    static TJValue* create_number_from_parts_as_exponent(const bool& is_negative, const unsigned long long& unsigned_whole_number, const unsigned long long& unsigned_fraction, const unsigned int fraction_exponent, const int exponent, const parse_options& options = {})
    {
      const auto& max_number_of_digits = static_cast<unsigned int>(TJ_MAX_NUMBER_OF_DIGGITS);
      if (unsigned_whole_number == 0)
      {
        if (unsigned_fraction == 0)
        {
          // zero is a positive number
          return new TJValueNumberInt(0ull, false, options);
        }

        // the first significant digit of the fraction becomes the whole number.
        // 0.0012e+6 has 2 leading zeros so the 1 is moved 3 places to the left, 1.2e+3
        const auto& fraction_length = get_number_of_digits(unsigned_fraction);
        const auto& leading_zeros = fraction_exponent - fraction_length;
        unsigned long long shifted_unsigned_fraction = 0;
        const auto& shifted_unsigned_whole_number = shift_number_right(unsigned_fraction, fraction_length - 1, shifted_unsigned_fraction);
        return new TJValueNumberExponent(
          shifted_unsigned_whole_number,
          shifted_unsigned_fraction,
          fraction_length - 1,
          exponent - static_cast<int>(leading_zeros + 1),
          is_negative, options);
      }

      // the whole number is moved to a single digit, the rest of the digits are moved to the fraction.
      // 123.45e+6 the 23 is moved to the front of the fraction, 1.2345e+8
      const auto& number_of_digit_whole = get_number_of_digits(unsigned_whole_number);
      const unsigned int whole_number_shift = number_of_digit_whole - 1;
      unsigned long long whole_number_remainder = 0;
      const auto& shifted_unsigned_whole_number = shift_number_right(unsigned_whole_number, whole_number_shift, whole_number_remainder);

      unsigned long long shifted_unsigned_fraction = 0;
      unsigned int shifted_fraction_exponent = 0;
      if (whole_number_remainder == 0)
      {
        // only zeros were moved, (or nothing at all), so the fraction just has more leading zeros.
        // 100.5e+6 becomes 1.005e+8
        shifted_unsigned_fraction = unsigned_fraction;
        shifted_fraction_exponent = unsigned_fraction == 0 ? 0 : whole_number_shift + fraction_exponent;
      }
      else if (whole_number_shift + fraction_exponent <= max_number_of_digits)
      {
        // everything fits, we just put the remainder in front of the fraction.
        shifted_unsigned_fraction = shift_number_left(whole_number_remainder, fraction_exponent) + unsigned_fraction;
        shifted_fraction_exponent = whole_number_shift + fraction_exponent;
      }
      else
      {
        // we cannot keep all the digits, so we keep as many of the fraction as we can.
        const unsigned int fraction_digits_to_keep = max_number_of_digits - whole_number_shift;
        unsigned long long ignored = 0;
        shifted_unsigned_fraction = shift_number_left(whole_number_remainder, fraction_digits_to_keep)
          + shift_number_right(unsigned_fraction, fraction_exponent - fraction_digits_to_keep, ignored);
        shifted_fraction_exponent = max_number_of_digits;
      }

      return new TJValueNumberExponent(
        shifted_unsigned_whole_number,
        shifted_unsigned_fraction,
        shifted_fraction_exponent,
        exponent + static_cast<int>(whole_number_shift),
        is_negative, options);
    }

    static TJValue* try_create_number_from_parts_positive_exponent_no_whole_number(const bool& is_negative, const unsigned long long& unsigned_fraction, const unsigned int fraction_exponent, const unsigned int exponent, const parse_options& options = {})
    {
      if (exponent >= fraction_exponent)
      {
        // the whole fraction moves to the whole number, 0.0012e+6 becomes 1200
        // so the number is the fraction shifted by what is left of the exponent.
        const auto& shift = exponent - fraction_exponent;
        if (shift <= static_cast<unsigned int>(TJ_MAX_NUMBER_OF_DIGGITS) &&
          unsigned_fraction <= std::numeric_limits<unsigned long long>::max() / fast_power_of_10(shift))
        {
          return new TJValueNumberInt(shift_number_left(unsigned_fraction, shift), is_negative, options);
        }

        // the number is too big, so we keep it as an exponent, 0.12e+30 becomes 1.2e+29
        return create_number_from_parts_as_exponent(is_negative, 0ull, unsigned_fraction, fraction_exponent, static_cast<int>(exponent), options);
      }

      // the number is something like 0.00001e+3 the fraction_exponent is 4 and the exponent is 3
      // so we can just move the fraction to the left the whole number will remain zero
      const auto& shifted_fraction_exponent = fraction_exponent - exponent;
      if (shifted_fraction_exponent <= TJ_MAX_NUMBER_OF_DIGGITS)
      {
        // the number cannot be an int as it would mean that both
        // the whole number and the fraction are zer0
        return new TJValueNumberFloat(0ull, unsigned_fraction, shifted_fraction_exponent, is_negative, options);
      }

      // the fraction is too long to be kept as a float, so we keep it as an exponent.
      return create_number_from_parts_as_exponent(is_negative, 0ull, unsigned_fraction, fraction_exponent, static_cast<int>(exponent), options);
    }

    static TJValue* try_create_number_from_parts_positive_exponent(const bool& is_negative, const unsigned long long& unsigned_whole_number, const unsigned long long& unsigned_fraction, const unsigned int fraction_exponent, const unsigned int exponent, const parse_options& options = {})
    {
      const auto number_of_digit_whole = get_number_of_digits(unsigned_whole_number);

      // case 1:
      //   The total number is less than TJ_MAX_NUMBER_OF_DIGGITS
      //   so we can get rid of the exponent altogether.
      if (fraction_exponent <= exponent && number_of_digit_whole + exponent <= TJ_MAX_NUMBER_OF_DIGGITS)
      {
        // we know that the fraction will disapear because it is smaller than the total fraction
        // we want to first move the whole number by the number of fractions
        auto shifted_unsigned_whole_number = shift_number_left(unsigned_whole_number, fraction_exponent);
        // then add the fraction
        shifted_unsigned_whole_number += unsigned_fraction;
        // then shift it again with the rest of the exponent
        shifted_unsigned_whole_number = shift_number_left(shifted_unsigned_whole_number, exponent - fraction_exponent);

        return new TJValueNumberInt(shifted_unsigned_whole_number, is_negative, options);
      }

      if (fraction_exponent > exponent && (number_of_digit_whole + exponent) <= TJ_MAX_NUMBER_OF_DIGGITS)
      {
        // we now know that the fraction will not completely shift.
        // so we must move the whole number by the number of expoent
        auto shifted_unsigned_whole_number = shift_number_left(unsigned_whole_number, exponent);

        // we then want to shift the fraction by the number of exponent and add that to the list.
        unsigned int shifted_unsigned_fraction_exponent = 0;
        unsigned long long shifted_unsigned_fraction = 0;
        shifted_unsigned_whole_number += shift_fraction_left(unsigned_fraction, fraction_exponent, exponent, shifted_unsigned_fraction, shifted_unsigned_fraction_exponent);

        // as we sifted the fraction by the number of exponent
        // then the size of the fraction is smaller by the exponent.
        return new TJValueNumberFloat(shifted_unsigned_whole_number, shifted_unsigned_fraction, shifted_unsigned_fraction_exponent, is_negative, options);
      }

      // case 2:
      //  The total number if more than TJ_MAX_NUMBER_OF_DIGGITS
      //  So we have to move the whole number to be a single digit.
      //  and the fraction to be shifted accordingly
      //  and the exponent moved.

      // case 2a:
      //  The whole number if zero ... in that case we have to shift the fraction to the first whole number.
      //  But we might not make it and in that case the whole number will remain to zero
      //  But the fraction will shift one way or the other.
      if (unsigned_whole_number == 0)
      {
        return try_create_number_from_parts_positive_exponent_no_whole_number(is_negative, unsigned_fraction, fraction_exponent, exponent, options);
      }

      // case 2b:
      //   The whole number is more than zero _and_ the fraction is also non zero.
      //   The total is, (currently), greater than TJ_MAX_NUMBER_OF_DIGGITS
      //   so we move the whole number to be a single digit and the exponent is moved accordingly.
      return create_number_from_parts_as_exponent(is_negative, unsigned_whole_number, unsigned_fraction, fraction_exponent, static_cast<int>(exponent), options);
    }

    static TJValue* try_create_number_from_parts_negative_exponent(const bool& is_negative, const unsigned long long& unsigned_whole_number, const unsigned long long& unsigned_fraction, const unsigned int fraction_exponent, const unsigned int exponent, const parse_options& options = {})
    {
      // if the number is something like 123.456 with e=2
      // then the number will become 12345.6 e=0
      // so we need the number of digits.
      const auto& number_of_digit_whole = get_number_of_digits(unsigned_whole_number);
      const auto& number_of_digit_fraction = get_number_of_digits(unsigned_fraction);

      // case 1:
      //   The total number is less than TJ_MAX_NUMBER_OF_DIGGITS
      //   so we can get rid of the exponent altogether.
      //   But if the whole number is not zero, the digits we move from the whole number are shifted
      //   by the fraction_exponent, (leading zeros included), so that must also fit.
      if (number_of_digit_whole + number_of_digit_fraction + exponent <= TJ_MAX_NUMBER_OF_DIGGITS &&
        (unsigned_whole_number == 0 || fraction_exponent + exponent <= static_cast<unsigned int>(TJ_MAX_NUMBER_OF_DIGGITS)))
      {
        // we will shift the whole number to the left right by the number of exponents.
        // so 2e-3 would become 0.002
        // then we wil shift the number of fraction to the right by the number if exponent.
        // we will then add the two together.
        unsigned long long shifted_unsigned_fraction = 0;
        const auto& shifted_unsigned_whole_number = shift_number_right(
          unsigned_whole_number,
          exponent,
          shifted_unsigned_fraction);

        // we then need to shift the faction iseft to the right a little so we can add the given fraction.
        shifted_unsigned_fraction = shift_number_left(shifted_unsigned_fraction, fraction_exponent);
        shifted_unsigned_fraction += unsigned_fraction;

        if (shifted_unsigned_fraction == 0)
        {
          return new TJValueNumberInt(shifted_unsigned_whole_number, is_negative, options);
        }

        const auto& shifted_fraction_exponent = fraction_exponent + exponent;
        return new TJValueNumberFloat(shifted_unsigned_whole_number, shifted_unsigned_fraction, shifted_fraction_exponent, is_negative, options);
      }

      // case 2:
      //  The total number if more than TJ_MAX_NUMBER_OF_DIGGITS
      //  So we have to move the whole number to be a single digit.
      //  and the fraction to be shifted accordingly
      //  and the exponent moved.

      // case 2a:
      //  The whole number if zero ... in that case we have to shift the fraction to the first whole number.
      //  But we might not make it and in that case the whole number will remain to zero
      //  But the fraction will shift one way or the other.
      if (unsigned_whole_number == 0)
      {
        return try_create_number_from_parts_negative_exponent_no_whole_number(is_negative, unsigned_fraction, fraction_exponent, exponent, options);
      }

      // case 2b:
      //   The whole number is more than zero _and_ the fraction is also non zero.
      //   The total is, (currently), greater than TJ_MAX_NUMBER_OF_DIGGITS
      //   so we move the whole number to be a single digit and the exponent is moved accordingly.
      return create_number_from_parts_as_exponent(is_negative, unsigned_whole_number, unsigned_fraction, fraction_exponent, -1 * static_cast<int>(exponent), options);
    }

    static TJValue* try_create_number_from_parts_negative_exponent_no_whole_number(const bool& is_negative, const unsigned long long& unsigned_fraction, const unsigned int fraction_exponent, const unsigned int exponent, const parse_options& options = {})
    {
      //
      // remember that this is a negative exponent ...
      //

      // if we have a fraction and no whole number then we can move the number to the right
      unsigned int shifted_unsigned_fraction_exponent = 0;
      unsigned long long shifted_unsigned_fraction = 0;
      const auto& fraction_length = get_number_of_digits(unsigned_fraction);
      const auto& leading_zeros = fraction_exponent - fraction_length;
      // we just want the first number so we are passing a 1x exponent only
      // but we need to add the number of leading zeros to make sure that we shift properly.
      const auto& shifted_unsigned_whole_number = shift_fraction_left(unsigned_fraction, fraction_exponent, leading_zeros + 1, shifted_unsigned_fraction, shifted_unsigned_fraction_exponent);

      const auto& actual_shifted_fraction_exponent = exponent + (fraction_exponent - shifted_unsigned_fraction_exponent);

      if (actual_shifted_fraction_exponent <= TJ_MAX_NUMBER_OF_DIGGITS)
      {
        // there is no whole number and the exponent is negative so the number is less than one
        // the fraction remains the same, it just has more leading zeros, 0.12e-1 becomes 0.012
        return new TJValueNumberFloat(0ull, unsigned_fraction, fraction_exponent + exponent, is_negative, options);
      }

      // TODO: Cases where exponent is > than TJ_MAX_NUMBER_OF_DIGGITS
      return new TJValueNumberExponent(
        shifted_unsigned_whole_number,
        shifted_unsigned_fraction,
        shifted_unsigned_fraction_exponent,
        -1 * actual_shifted_fraction_exponent,
        is_negative, options);
    }

    static TJValue* try_create_number_from_parts(const bool& is_negative, const unsigned long long& unsigned_whole_number, const unsigned long long& unsigned_fraction, const unsigned int fraction_exponent, const int exponent, const parse_options& options = {})
    {
      // no exponent number is int or float
      if (exponent == 0)
      {
        return try_create_number_from_parts_no_exponent(is_negative, unsigned_whole_number, unsigned_fraction, fraction_exponent, options);
      }

      // positive exponent.
      if (exponent > 0)
      {
        return try_create_number_from_parts_positive_exponent(is_negative, unsigned_whole_number, unsigned_fraction, fraction_exponent, exponent, options);
      }

      // the exponent is negative, so we need to either shift the whole number and the fraction
      // but we have to be careful how it is shifted so we do not overflow one way or another.
      const auto& positive_exponent = -1 * exponent;
      return try_create_number_from_parts_negative_exponent(is_negative, unsigned_whole_number, unsigned_fraction, fraction_exponent, positive_exponent, options);
    }

    /// <summary>
    /// The function looks for a whole number and stops as soon as we find decimal and/or exponent.
    /// </summary>
    /// <param name="p">The current string pointer.</param>
    /// <returns></returns>
    static TJCHAR* try_read_whole_number(const TJCHAR*& p, ParseResult& parse_result)
    {
      const TJCHAR* start = nullptr;
      int found_spaces = 0;
      while (*p != TJ_NULL_TERMINATOR)
      {
        switch (*p)
        {
          TJ_CASE_SPACE
            if (nullptr != start)
            {
              ++found_spaces;
            }
          p++;
          break;

          TJ_CASE_DIGIT
            if (nullptr == start)
            {
              start = p; // this is the start
            }
          if (found_spaces > 0)
          {
            // ERROR: Number has a space between it.
            parse_result.assign_exception_message(p, "Number has a space between it.");
            return nullptr;
          }
          p++;
          break;

        default:
          return read_string(start, p, found_spaces);
        }
      }

      return read_string(start, p, found_spaces);
    }

    static TJCHAR* read_string(const TJCHAR* start, const TJCHAR* end, int spaces)
    {
      if (nullptr == start)
      {
        // ERROR: unknown character
        return nullptr;
      }
      // Calculate the length of the text inside the quotes
      const auto& length = static_cast<unsigned int>(end - start - spaces);
      // Allocate memory for the result string
      TJCHAR* result = new TJCHAR[length + 1];
      TJHelper::copy_string(start, result, length);
      result[length] = TJ_NULL_TERMINATOR; // Null-terminate the string
      return result;
    }

    static TJCHAR* try_read_whole_number_as_fraction(const TJCHAR*& p, ParseResult& parse_result)
    {
      // try read the number
      auto whole_number = try_read_whole_number(p, parse_result);
      if (nullptr == whole_number)
      {
        parse_result.assign_exception_message(p, "Fraction does not have a number after the token '.'");
        return nullptr;
      }
      // trip the trailling zeros are they are not needed in a fraction
      // but we need to make sure that we have at least one
      // so 42.000000 becomes 42.0
      auto len = TJHelper::string_length(whole_number);
      while (len > 1 && whole_number[len - 1] == '0')
      {
        whole_number[len - 1] = TJ_NULL_TERMINATOR;
        --len;
      }
      return whole_number;
    }

    /// <summary>
    /// Convert a string of digits to an unsigned long long, but stop before the number overflows
    /// or before we read more than maximum_number_of_significant_digits, (leading zeros are not significant).
    /// </summary>
    /// <param name="p">The string of digits, it should only contain digits.</param>
    /// <param name="maximum_number_of_significant_digits">The maximum number of significant digits we want to read.</param>
    /// <param name="number">The number we read.</param>
    /// <returns>The number of digits we read, if it is less than the length of the string then the rest of the digits were ignored.</returns>
    static unsigned int fast_string_to_unsigned_long_long_without_overflow(const TJCHAR* p, const unsigned int maximum_number_of_significant_digits, unsigned long long& number)
    {
      number = 0;
      unsigned int number_of_digits_read = 0;
      unsigned int number_of_significant_digits = 0;
      while (*p >= '0' && *p <= '9')
      {
        const auto& digit = static_cast<unsigned long long>(*p - '0');
        if (number != 0 || digit != 0)
        {
          if (number_of_significant_digits >= maximum_number_of_significant_digits)
          {
            break;
          }
          if (number > (std::numeric_limits<unsigned long long>::max() - digit) / 10)
          {
            break;
          }
          ++number_of_significant_digits;
        }
        number = fast_multiply_by_10(number) + digit;
        ++number_of_digits_read;
        ++p;
      }
      return number_of_digits_read;
    }

    /// <summary>
    /// Check if a string of digits contains at least one non zero digit.
    /// </summary>
    /// <param name="p">The string of digits, it should only contain digits.</param>
    /// <returns>True if at least one of the digits is not zero.</returns>
    static bool has_non_zero_digit(const TJCHAR* p)
    {
      while (*p >= '0' && *p <= '9')
      {
        if (*p != '0')
        {
          return true;
        }
        ++p;
      }
      return false;
    }

    static unsigned long long fast_string_to_long_long(const TJCHAR* p)
    {
      // the numbers are unsigned and should only contain digits.
      // so we do not have signs or letters to worry about.
      long long result = 0;
      while (*p != TJ_NULL_TERMINATOR)
      {
        TJCHAR c = *p;
        switch (c)
        {
          // it might sound silly to do it that way but it is faster
          // than doing something like result += c - '0'
        case '0':
          result = TJHelper::fast_multiply_by_10(result);
          p++;
          break;

        case '1':
          result = TJHelper::fast_multiply_by_10(result);
          result += 1;
          p++;
          break;

        case '2':
          result = TJHelper::fast_multiply_by_10(result);
          result += 2;
          p++;
          break;

        case '3':
          result = TJHelper::fast_multiply_by_10(result);
          result += 3;
          p++;
          break;

        case '4':
          result = TJHelper::fast_multiply_by_10(result);
          result += 4;
          p++;
          break;

        case '5':
          result = TJHelper::fast_multiply_by_10(result);
          result += 5;
          p++;
          break;

        case '6':
          result = TJHelper::fast_multiply_by_10(result);
          result += 6;
          p++;
          break;

        case '7':
          result = TJHelper::fast_multiply_by_10(result);
          result += 7;
          p++;
          break;

        case '8':
          result = TJHelper::fast_multiply_by_10(result);
          result += 8;
          p++;
          break;

        case '9':
          result = TJHelper::fast_multiply_by_10(result);
          result += 9;
          p++;
          break;

        default:
          // ERROR: only numbers are expected.
          return 0ull;
        }
      }
      return result;
    }

    static bool has_possible_double_zero(const TJCHAR* p)
    {
      if (p[0] == TJ_NULL_TERMINATOR || p[1] == TJ_NULL_TERMINATOR || p[0] != '0')
      {
        return false;
      }
      // if the number is 0121 then it is wrong
      // but if we have 0.121 then it is valid
      return p[0] == '0' && p[1] != '.';
    }

    static TJValue* try_read_hex_number(const TJCHAR*& p, bool is_negative, const parse_options& options)
    {
      p += 2; // skip 0x
      const TJCHAR* start = p;
      while (TJHelper::is_hex(*p))
      {
        p++;
      }
      if (p == start)
      {
        return nullptr;
      }
      unsigned int length = static_cast<unsigned int>(p - start);
      TJCHAR* hex = new TJCHAR[length + 1];
      TJHelper::copy_string(start, hex, length);
      hex[length] = TJ_NULL_TERMINATOR;
      long long decimal = TJHelper::fast_hex_to_decimal(hex);
      delete[] hex;
      if (decimal < 0) return nullptr;
      return new TJValueNumberInt(is_negative ? -1 * decimal : decimal, options);
    }

    static TJValue* try_read_special_number(const TJCHAR*& p, bool is_negative, const parse_options& options)
    {
      if (options.specification != parse_options::json5_1_0_0) return nullptr;

      if (TJHelper::starts_with(p, TJCHARPREFIX("NaN")))
      {
        p += 3;
        return new TJValueNumberFloat(std::numeric_limits<long double>::quiet_NaN(), options);
      }
      if (TJHelper::starts_with(p, TJCHARPREFIX("Infinity")))
      {
        p += 8;
        return new TJValueNumberFloat(is_negative ? -1.0L * std::numeric_limits<long double>::infinity() : std::numeric_limits<long double>::infinity(), options);
      }
      return nullptr;
    }

    /// <summary>
    /// Try and read a number given a string.
    /// </summary>
    /// <param name="p"></param>
    /// <param name="parse_result"></param>
    /// <returns></returns>
    static TJValue* try_read_number(const TJCHAR*& p, ParseResult& parse_result)
    {
      const TJCHAR* number_start = p;
      bool is_negative = false;
      if (*p == '-')
      {
        is_negative = true;
        p++;
      }
      else if (*p == '+' && parse_result.options().specification == parse_options::json5_1_0_0)
      {
        p++;
      }

      // JSON5 Special values
      auto special = try_read_special_number(p, is_negative, parse_result.options());
      if (special) return special;

      // JSON5 Hexadecimal
      if (parse_result.options().specification == parse_options::json5_1_0_0 && *p == '0' && (*(p + 1) == 'x' || *(p + 1) == 'X'))
      {
        return try_read_hex_number(p, is_negative, parse_result.options());
      }

      // then try and read the digit(s).
      auto possible_number = try_read_whole_number(p, parse_result);
      if (nullptr == possible_number)
      {
        if (*p == '.' && parse_result.options().specification == parse_options::json5_1_0_0)
        {
          // Leading decimal point
          possible_number = new TJCHAR[2];
          possible_number[0] = '0';
          possible_number[1] = TJ_NULL_TERMINATOR;
        }
        else
        {
          // ERROR: Could not locate the number.
          return nullptr;
        }
      }

      if (has_possible_double_zero(possible_number) && parse_result.options().specification != parse_options::json5_1_0_0)
      {
        // ERROR: Numbers cannot have leading zeros
        parse_result.assign_exception_message(number_start, "Numbers cannot have leading zeros.");
        delete[] possible_number;
        return nullptr;
      }

      // convert that number to an unsigned long long
      // if the number is too big, (more than 18446744073709551615), we keep the digits that fit
      // and the digits we could not read are added to the exponent, (we lose some precision).
      unsigned long long unsigned_whole_number = 0;
      const auto& number_of_whole_digits = string_length(possible_number);
      const auto& number_of_whole_digits_read = fast_string_to_unsigned_long_long_without_overflow(possible_number, number_of_whole_digits, unsigned_whole_number);
      const auto& number_of_whole_digits_ignored = number_of_whole_digits - number_of_whole_digits_read;
      if (has_non_zero_digit(possible_number + number_of_whole_digits_read))
      {
        parse_result.raise(parse_options::message_type::warning, number_start, TJCHARPREFIX("Whole number exceeds supported precision, some digits were truncated."));
      }
      delete[] possible_number;

      // read the fraction if there is one.
      unsigned long long unsigned_fraction = 0;
      unsigned int fraction_exponent = 0;
      if (*p == '.')
      {
        p++;
        const auto& possible_fraction_number = try_read_whole_number_as_fraction(p, parse_result);
        if (nullptr == possible_fraction_number)
        {
          if (parse_result.options().specification == parse_options::json5_1_0_0)
          {
            // Trailing decimal point is OK
            unsigned_fraction = 0;
            fraction_exponent = 0;
          }
          else
          {
            // ERROR: we cannot have a number like '-12.' or '42.
            return nullptr;
          }
        }
        else
        {
          if (number_of_whole_digits_ignored == 0)
          {
            // Keep at most TJ_MAX_NUMBER_OF_DIGGITS significant digits; leading zeros are preserved.
            fraction_exponent = fast_string_to_unsigned_long_long_without_overflow(possible_fraction_number, static_cast<unsigned int>(TJ_MAX_NUMBER_OF_DIGGITS), unsigned_fraction);
            if (has_non_zero_digit(possible_fraction_number + fraction_exponent))
            {
              parse_result.raise(parse_options::message_type::warning, number_start, TJCHARPREFIX("Fraction exceeds supported precision, some digits were truncated."));
            }
          }
          else if (has_non_zero_digit(possible_fraction_number))
          {
            parse_result.raise(parse_options::message_type::warning, number_start, TJCHARPREFIX("Whole number exceeds supported precision, the fraction was ignored."));
          }
          delete[] possible_fraction_number;
        }
      }

      // try read the exponent if there is one.
      // the digits of the whole number we could not read are added to the exponent
      long long exponent = static_cast<long long>(number_of_whole_digits_ignored);
      if (*p == 'e' || *p == 'E')
      {
        p++;

        bool is_negative_exponent = false;
        if (*p == '-')
        {
          is_negative_exponent = true;
          p++;
        }
        else if (*p == '+')
        {
          p++;
        }
        const auto& possible_exponent = try_read_whole_number(p, parse_result);
        if (nullptr == possible_exponent)
        {
          // ERROR: we cannot have a number like '-12e' or '42e
          parse_result.assign_exception_message(p, "Number has exponent 'e' or 'E' but does not have a number.");
          return nullptr;
        }

        // read the exponent without overflowing, if we cannot read all of it then it is too big.
        unsigned long long unsigned_exponent = 0;
        const auto& number_of_exponent_digits = string_length(possible_exponent);
        const auto& number_of_exponent_digits_read = fast_string_to_unsigned_long_long_without_overflow(possible_exponent, number_of_exponent_digits, unsigned_exponent);
        delete[] possible_exponent;
        if (number_of_exponent_digits_read != number_of_exponent_digits || unsigned_exponent > static_cast<unsigned long long>(TJ_MAX_EXPONENT))
        {
          parse_result.assign_exception_message(number_start, "Number exponent is out of range.");
          return nullptr;
        }

        // as per the spec it is allowed to have 1e00
        exponent += is_negative_exponent ? -1 * static_cast<long long>(unsigned_exponent) : static_cast<long long>(unsigned_exponent);
      }

      // the exponent could have grown because the whole number was too big.
      if (exponent > TJ_MAX_EXPONENT || exponent < -1 * TJ_MAX_EXPONENT)
      {
        parse_result.assign_exception_message(number_start, "Number exponent is out of range.");
        return nullptr;
      }
      return try_create_number_from_parts(is_negative, unsigned_whole_number, unsigned_fraction, fraction_exponent, static_cast<int>(exponent), parse_result.options());
    }

    /// <summary>
    /// We are moving the ownership of the TJMember to the array.
    /// If the array is not created we will create it and add the value.
    /// Duplicate values will be overwritten here, the old value will be removed and the new one added.
    /// </summary>
    /// <param name="member"></param>
    /// <param name="members"></param>
    /// <returns>True if a member with the same name was replaced.</returns>
    static bool move_member_to_members(TJMember* member, TJDICTIONARY*& members)
    {
      if (nullptr == members)
      {
        members = new TJDICTIONARY();
      }

      if (nullptr == member->name())
      {
#if TJ_INCLUDE_STDVECTOR == 1
        members->push_back(member);
#else
        members->set_or_replace(member);
#endif
        return false;
      }

#if TJ_INCLUDE_STDVECTOR == 1
      else
      {
        auto current = std::find_if(members->begin(), members->end(), [&](TJMember*& elem)
          {
            return TJHelper::are_same(elem->name(), member->name(), true);
          });
        if (current != members->end())
        {
          delete* current;
          *current = member;
          return true;
        }
      }
      members->push_back(member);
      return false;
#else
      return members->set_or_replace(member);
#endif
    }

    /// <summary>
    /// Move the member to the members while we are parsing,
    /// if the member replaced a duplicate key we raise a trace message with the position of that key.
    /// </summary>
    /// <param name="member"></param>
    /// <param name="members"></param>
    /// <param name="parse_result"></param>
    /// <param name="position">Where the member started in the source.</param>
    static void move_member_to_members(TJMember* member, TJDICTIONARY*& members, const ParseResult& parse_result, const TJCHAR* position)
    {
      if (move_member_to_members(member, members))
      {
        parse_result.raise(parse_options::message_type::trace, position, TJCHARPREFIX("Duplicate key found, overwriting."));
      }
    }

    static TJMember* try_read_unquoted_string_and_value(const TJCHAR*& p, ParseResult& parse_result)
    {
      const TJCHAR* start = p;
      while (TJHelper::is_id_part(*p))
      {
        p++;
      }
      unsigned int length = static_cast<unsigned int>(p - start);
      TJCHAR* key = new TJCHAR[length + 1];
      TJHelper::copy_string(start, key, length);
      key[length] = TJ_NULL_TERMINATOR;

      if (!try_skip_colon(p))
      {
        delete[] key;
        parse_result.assign_exception_message(p, "Could not locate the expected colon after the unquoted key.");
        return nullptr;
      }

      auto value = try_read_Value(p, parse_result);
      if (nullptr == value)
      {
        delete[] key;
        return nullptr;
      }
      return TJMember::move(key, value, parse_result.options());
    }

    /// <summary>
    /// Try and read an object after we have read the openning bracket
    /// This is to prevent having to read the same char more than once.
    /// </summary>
    /// <param name="p"></param>
    /// <returns></returns>
    static TJValue* try_continue_read_object(const TJCHAR*& p, ParseResult& parse_result)
    {
      if (parse_result.current_depth() >= parse_result.options().max_depth)
      {
        // Error: We reached the max depth
        parse_result.assign_exception_message(p, "Reached the max parse depth (object).");
        return nullptr;
      }
      //  assume no members in that object.
      bool found_comma = false;
      TJDICTIONARY* members = nullptr;
      bool after_string = false;
      bool waiting_for_a_string = false;
      while (*p != TJ_NULL_TERMINATOR)
      {
        TJCHAR c = *p;
        switch (c)
        {
          TJ_CASE_SPACE
            p++;
          break;

        case '\v':
        case '\f':
          if (parse_result.options().specification == parse_options::json5_1_0_0)
          {
            p++;
            break;
          }
          else
          {
            free_members(members);
            parse_result.assign_exception_message(p, "Unknown character.");
            return nullptr;
          }

        TJ_CASE_SOLIDUS
        {
          auto comment = try_continue_read_comment(p, parse_result);
          if (comment == nullptr)
          {
            free_members(members);
            return nullptr;
          }
          TJCHAR* empty_key = nullptr;
          auto member = TJMember::move(empty_key, comment, parse_result.options());
          move_member_to_members(member, members, parse_result, p);
          // we are NOT waiting for a string, and we are NOT after a string
          // so that we can find the next actual member or comma or end.
        }
        break;

        TJ_CASE_END_OBJECT
          // but is it what we expected?
          if (waiting_for_a_string && parse_result.options().specification != parse_options::json5_1_0_0)
          {
            // ERROR: unexpected end of object, there was a "," after
            //        the last string and we expected a string now, not a close "}"
            free_members(members);
            parse_result.assign_exception_message(p, "Unexpected end of object, there was a ', ' after the last string.");
            return nullptr;
          }
          p++;

          // we are done, we found it.
          // we give the ownership of the members over.
          return TJValueObject::move(members, parse_result.options());

        case TJ_ESCAPE_SINGLE_QUOTATION:
        {
          if (parse_result.options().specification != parse_options::json5_1_0_0)
          {
            free_members(members);
            parse_result.assign_exception_message(p, "Single quotes are only allowed in json5_1_0_0 specification.");
            return nullptr;
          }
        } 
        TJ_FALLTHROUGH;
        TJ_CASE_START_STRING
        {
          TJCHAR quote_char = c;

          // if we have members then it means we must have a comma
          // as we are expecting the elements to be separated by a comma
          // if we have no elements then it is the first one and it does not matter.
          if (after_string && !found_comma)
          {
            // ERROR: expected a comma after the last element
            free_members(members);
            parse_result.assign_exception_message(p, "Expected a comma after the last element.");
            return nullptr;
          }

          // we got our string, no longer waiting for one.
          waiting_for_a_string = false;

          // we are no longer after the string
          after_string = false;

          // read the actual string and value
          // that's the way it has to be.
          const TJCHAR* member_start = p;
          auto member = try_read_string_and_value(p, parse_result, quote_char);
          if (member == nullptr)
          {
            // ERROR: There was an error reading the name and/or the value
            free_members(members);
            return nullptr;
          }

          found_comma = false;
          move_member_to_members(member, members, parse_result, member_start);

          after_string = true;
          }
          break;

          TJ_CASE_COMMA
            if (!after_string)
            {
              // ERROR: found a comma out of order
              free_members(members);
              parse_result.assign_exception_message(p, "Found a comma out of order.");
              return nullptr;
            }
          // we are no longer after the string
          after_string = false;
          waiting_for_a_string = true;
          found_comma = true;
          p++;
          break;

        default:
          if (parse_result.options().specification == parse_options::json5_1_0_0)
          {
            if (TJHelper::is_json5_whitespace(c))
            {
              p++;
              break;
            }
            if (TJHelper::is_id_start(c))
            {
               if (after_string && !found_comma)
               {
                 free_members(members);
                 parse_result.assign_exception_message(p, "Expected a comma after the last element.");
                 return nullptr;
               }

               // we got our string, no longer waiting for one.
               waiting_for_a_string = false;

               // we are no longer after the string
               after_string = false;

               const TJCHAR* member_start = p;
               auto member = try_read_unquoted_string_and_value(p, parse_result);
               if (member == nullptr)
               {
                 free_members(members);
                 return nullptr;
               }

               found_comma = false;
               move_member_to_members(member, members, parse_result, member_start);
               after_string = true;
               break;
            }
          }

          // ERROR: unknown character
          free_members(members);
          parse_result.assign_exception_message(p, "Unknown character.");
          return nullptr;
        }
      }

      // ERROR end of the string was found and we didn't find what we needed.
      free_members(members);
      parse_result.assign_exception_message(p, "End of the string was found and we didn't find what we needed.");
      return nullptr;
    }

    /// <summary>
    /// Try and read an array after we have read the opening bracket.
    /// This is to prevent having to read the same char more than once.
    /// </summary>
    /// <param name="p"></param>
    /// <returns></returns>
    static TJValue* try_continue_read_array(const TJCHAR*& p, ParseResult& parse_result)
    {
      if (parse_result.current_depth() >= parse_result.options().max_depth)
      {
        // Error: We reached the max depth
        parse_result.assign_exception_message(p, "Reached the max parse depth (array).");
        return nullptr;
      }

      //  assume no values in that array
      TJLIST* values = nullptr;
      bool waiting_for_a_value = true;
      bool found_comma = false;
      while (*p != TJ_NULL_TERMINATOR)
      {
        TJCHAR c = *p;
        switch (c)
        {
          TJ_CASE_SPACE
            p++;
          break;

        case '\v':
        case '\f':
          if (parse_result.options().specification == parse_options::json5_1_0_0)
          {
            p++;
            break;
          }
          else
          {
            free_values(values);
            parse_result.assign_exception_message(p, "Unknown character.");
            return nullptr;
          }

        TJ_CASE_SOLIDUS
        {
          auto comment = try_continue_read_comment(p, parse_result);
          if (comment == nullptr)
          {
            free_values(values);
            return nullptr;
          }
          if (nullptr == values)
          {
            values = new TJLIST();
          }
#if TJ_INCLUDE_STDVECTOR == 1
          values->push_back(comment);
#else
          values->add(comment);
#endif
          // we are NOT waiting for a value, and we are NOT after a comma
          // so that we can find the next actual element or comma or end.
        }
        break;

        TJ_CASE_END_ARRAY
          if (found_comma && waiting_for_a_value && parse_result.options().specification != parse_options::json5_1_0_0)
          {
            // ERROR: unexpected end of array, there was a "," after
            //        the last value and we expected a value now, not a close "]"
            free_values(values);
            parse_result.assign_exception_message(p, "Unexpected end of array, there was a ', ' after the last string.");
            return nullptr;
          }
          p++;

          // we are done, we found it.
          // we give the ownership of the members over.
          return TJValueArray::move(values, parse_result.options());

          TJ_CASE_COMMA
            if (waiting_for_a_value)
            {
              // ERROR: found a comma out of order, (2 commas)
              free_values(values);
              parse_result.assign_exception_message(p, "Found a comma out of order, (2 commas).");
              return nullptr;
            }
          // we are now waiting for a value
          waiting_for_a_value = true;
          found_comma = true;
          p++;
          break;

        default:
          if (parse_result.options().specification == parse_options::json5_1_0_0 && TJHelper::is_json5_whitespace(c))
          {
            p++;
            break;
          }
          const TJCHAR* value_start = p;
          const auto& value = try_read_Value(p, parse_result);
          if (value == nullptr)
          {
            // ERROR: unknown character
            free_values(values);
            return nullptr;
          }
          if (nullptr == values)
          {
            values = new TJLIST();
          }
          else if (found_comma == false && !waiting_for_a_value)
          {
            // ERROR: We found a value but we expected a comma.
            delete value;
            free_values(values);
            parse_result.assign_exception_message(value_start, "We found a value but we expected a comma.");
            return nullptr;
          }
#if TJ_INCLUDE_STDVECTOR == 1
          values->push_back(value);
#else
          values->add(value);
#endif
          waiting_for_a_value = false;
          found_comma = false;
          break;
        }
      }

      // ERROR: end of the string was found and we didn't find what we needed.
      free_values(values);
      parse_result.assign_exception_message(p, "End of the string was found and we didn't find what we needed.");
      return nullptr;
    }

    static TJValue* try_read_Value(const TJCHAR*& p, ParseResult& parse_result)
    {
      while (*p != TJ_NULL_TERMINATOR)
      {
        TJCHAR c = *p;
        switch (c)
        {
          TJ_CASE_SPACE
            p++;
          break;

        case '\v':
        case '\f':
          if (parse_result.options().specification == parse_options::json5_1_0_0)
          {
            p++;
            break;
          }
          else
          {
            parse_result.assign_exception_message(p, "Unexpected Token while trying to read value.");
            return nullptr;
          }

        case TJ_ESCAPE_SINGLE_QUOTATION:
        {
          if (parse_result.options().specification != parse_options::json5_1_0_0)
          {
            parse_result.assign_exception_message(p, "Single quotes are only allowed in json5_1_0_0 specification.");
            return nullptr;
          }
        }
        TJ_FALLTHROUGH;
        TJ_CASE_START_STRING
        {
          TJCHAR quote_char = c;
          auto string_value = try_continue_read_string(++p, parse_result, quote_char);
          if (nullptr == string_value)
          {
            //  ERROR: could not read the string properly.
            return nullptr;
          }

          // whave read the string
          // no need to try and move further forward.
          return TJValueString::move(string_value, parse_result.options());
        }

        case 't':
          {
            auto true_value = try_continue_read_true(++p, parse_result);
            if (nullptr == true_value)
            {
              //  ERROR could not read the word 'true'
              parse_result.assign_exception_message(p - 1, "Could not read the word 'true'.");
              return nullptr;
            }
            return true_value;
          }

        case 'f':
        {
          auto false_value = try_continue_read_false(++p, parse_result);
          if (nullptr == false_value)
          {
            //  ERROR: could not read the word 'false'
            parse_result.assign_exception_message(p - 1, "Could not read the word 'false'.");
            return nullptr;
          }
          return false_value;
        }

        case 'n':
        {
          auto null_value = try_continue_read_null(++p, parse_result);
          if (nullptr == null_value)
          {
            //  ERROR: could not read the word 'null'
            parse_result.assign_exception_message(p - 1, "Could not read the word 'null'.");
            return nullptr;
          }
          return null_value;
        }

        TJ_CASE_SOLIDUS
        {
          auto comment = try_continue_read_comment(p, parse_result);
          if (comment == nullptr)
          {
            return nullptr;
          }
          return comment;
        }

        case 'N':
        case 'I':
          if (parse_result.options().specification != parse_options::json5_1_0_0)
          {
            parse_result.assign_exception_message(p, "Unexpected Token while trying to read value.");
            return nullptr;
          }
          TJ_FALLTHROUGH;
        case '.':
          if (c == '.' && parse_result.options().specification != parse_options::json5_1_0_0)
          {
             parse_result.assign_exception_message(p, "Unexpected Token while trying to read value.");
             return nullptr;
          }
          TJ_FALLTHROUGH;
        TJ_CASE_DIGIT
          TJ_CASE_SIGN
        {
          auto number = try_read_number(p, parse_result);
          if (nullptr == number)
          {
            //  ERROR: could not read number
            return nullptr;
          }
          return number;
        }

          TJ_CASE_BEGIN_ARRAY
        {
          // an array within an array
          parse_result.push_depth();
          auto tjvalue_array = try_continue_read_array(++p, parse_result);
          if (tjvalue_array == nullptr)
          {
            // Error: something went wrong reading an array, the error was logged.
            return nullptr;
          }
          parse_result.pop_depth();
          return tjvalue_array;
        }

          TJ_CASE_BEGIN_OBJECT
        {
          // an object within the object
          parse_result.push_depth();
          auto tjvalue_object = try_continue_read_object(++p, parse_result);
          if (tjvalue_object == nullptr)
          {
            // Error: something went wrong reading an object, the error was logged.
            return nullptr;
          }
          parse_result.pop_depth();
          return tjvalue_object;
        }

        default:
          if (parse_result.options().specification == parse_options::json5_1_0_0 && TJHelper::is_json5_whitespace(c))
          {
            p++;
            break;
          }
          // ERROR: Unexpected Token while trying to read value.
          parse_result.assign_exception_message(p, "Unexpected Token while trying to read value.");
          return nullptr;
        }
      }

      // ERROR: Unable to read a string and/or value
      return nullptr;
    }

    static TJMember* try_read_string_and_value(const TJCHAR*& p, ParseResult& parse_result, TJCHAR quote_char)
    {
      // first we look for the string, all the elements are supposed to have one.
      auto string_value = try_continue_read_string(++p, parse_result, quote_char);
      if (string_value == nullptr)
      {
        //  ERROR: could not read the string
        return nullptr;
      }

      // then we look for the colon
      // only white spaces and the colon are allowed here.
      if (!try_skip_colon(p))
      {
        delete[] string_value;
        //  ERROR: could not locate the expected colon after the key value
        parse_result.assign_exception_message(p, "Could not locate the expected colon after the key value.");
        return nullptr;
      }

      auto value = try_read_Value(p, parse_result);
      if (nullptr == value)
      {
        delete[] string_value;
        //  ERROR: Could not read the value, the error was logged.
        return nullptr;
      }
      return TJMember::move(string_value, value, parse_result.options());
    }

    /// <summary>
    /// Return true of the content of the given source has a utf-8 bom
    /// </summary>
    /// <param name="source"></param>
    /// <returns></returns>
    static bool has_utf8_bom(const TJCHAR* source)
    {
      if (source == nullptr)
      {
        return false;
      }

      const auto& c0 = *source;
      if (c0 != TJ_UTF8_BOM0)
      {
        return false;
      }
      const auto& c1 = *(source + 1);
      if (c1 != TJ_UTF8_BOM1)
      {
        return false;
      }
      const auto& c2 = *(source + 2);
      if (c2 != TJ_UTF8_BOM2)
      {
        return false;
      }

      // if we are here, then it is utf-8
      return true;
    }
  };  // Helper class

  ///////////////////////////////////////
  /// TJ

  /// <summary>
  /// Write a value to a file.
  /// </summary>
  /// <param name="file_path">The path of the file.</param>
  /// <param name="root">the value we are writing</param>
  /// <param name="write_options">The options we will be using to write</param>
  /// <returns></returns>
  bool TJ::write_file(const TJCHAR* file_path, const TJValue& root, const write_options& write_options)
  {
    return internal_write_file(file_path, root, write_options);
  }

  /// <summary>
  /// Parse a json file
  /// </summary>
  /// <param name="source">The source file we are trying to parse.</param>
  /// <param name="parse_options">The option we want to use when parsing this.</param>
  /// <returns></returns>
  TJValue* TJ::parse_file(const TJCHAR* file_path, const parse_options& parse_options)
  {
    // sanity check
    if (nullptr == file_path)
    {
      ParseResult parse_result(parse_options);
      parse_result.assign_exception_message_and_throw("The given file path is null!");
      return nullptr;
    }

#if TJ_USE_CHAR == 1
#if defined(_WIN32)
    struct _stat path_stat;
    if (_stat(file_path, &path_stat) == 0 && (path_stat.st_mode & _S_IFDIR) != 0)
#else
    struct stat path_stat;
    if (stat(file_path, &path_stat) == 0 && S_ISDIR(path_stat.st_mode))
#endif
    {
      report_file_open_error(file_path, EISDIR, parse_options);
      return nullptr;
    }
#endif

    std::ifstream file(file_path, std::ios::binary | std::ios::ate);
    if (!file.is_open())
    {
      // ERROR: Could not open the file
      report_file_open_error(file_path, errno, parse_options);
      return nullptr;
    }

    std::streamsize file_size = file.tellg();
    file.seekg(0, std::ios::beg);

    TJCHAR* buffer = new TJCHAR[static_cast<size_t>(file_size) + 1];
    if (!file.read(buffer, file_size))
    {
      delete[] buffer;
      ParseResult parse_result(parse_options);
      parse_result.assign_exception_message_and_throw("There was an error trying to read the file!");
      return nullptr;
    }
    buffer[file_size] = TJ_NULL_TERMINATOR;

    // we can explicitly close the file to free the resources.
    file.close();

    try
    {
      // parse the file.
      auto value = internal_parse(buffer, parse_options);

      // get rid of the buffer
      delete[] buffer;

      // return whatever we managed to read out of the file.
      return value;
    }
    catch (...)
    {
      // get rid of the buffer
      delete[] buffer;

      // rethrow.
      throw;
    }
  }

  /// <summary>
  /// Parse a json string
  /// </summary>
  /// <param name="source">The source we are trying to parse.</param>
  /// <param name="options">The option we want to use when parsing this.</param>
  /// <returns></parse_options>
  TJValue* TJ::parse(const TJCHAR* source, const parse_options& parse_options)
  {
    return internal_parse(source, parse_options);
  }

  TJValue* TJ::parse5(const TJCHAR* source, const parse_options& parse_options)
  {
    TinyJSON::parse_options options = parse_options;
    options.specification = TinyJSON::parse_options::json5_1_0_0;
    return internal_parse(source, options);
  }

  /// <summary>
  /// Return if the given source is valid or not.
  /// </summary>
  /// <param name="source"></param>
  /// <param name="parse_options"></param>
  /// <returns></returns>
  bool TJ::is_valid(const TJCHAR* source, const parse_options& parse_options)
  {
    auto* tj_value = internal_parse(source, parse_options);
    auto is_valid = tj_value != nullptr;
    delete tj_value;
    return is_valid;
  }

  /// <summary>
  /// Internal parsing of a json source
  /// We will use the option to throw, (or not).
  /// </summary>
  /// <param name="source"></param>
  /// <param name="parse_options"></param>
  /// <returns></returns>
  TJValue* TJ::internal_parse(const TJCHAR* source, const parse_options& parse_options)
  {
    // sanity check
    ParseResult parse_result(parse_options);
    if (nullptr == source)
    {

      parse_result.assign_exception_message_and_throw("The given source is null.");
      return nullptr;
    }

    // if we have a utf-8 content then we just skip those.
    if (TJHelper::has_utf8_bom(source))
    {
      source += 3;
    }

    // all the line/column positions are relative to the start of the source, (after the BOM).
    parse_result.set_source_begin(source);

    // we can only have one value and nothing else
    TJValue* value_found = nullptr;
    const TJCHAR* value_start = nullptr;
    while (*source != TJ_NULL_TERMINATOR)
    {
      TJCHAR c = *source;
      switch (c)
      {
        TJ_CASE_SPACE
          source++;
        break;

      case '\v':
      case '\f':
        if (parse_options.specification == parse_options::json5_1_0_0)
        {
          source++;
          break;
        }
        TJ_FALLTHROUGH;
      TJ_CASE_SOLIDUS
        {
          auto comment = TJHelper::try_continue_read_comment(source, parse_result);
          if (comment == nullptr)
          {
            TJASSERT(parse_result.has_exception_message());
            parse_result.throw_if_exception();
            return nullptr;
          }
          if (value_found == nullptr)
          {
            value_found = comment;
          }
          else
          {
            if (value_found->is_comment())
            {
              delete value_found;
              value_found = comment;
            }
            else
            {
              delete comment;
            }
          }
        }
        break;

      default:
        if (parse_options.specification == parse_options::json5_1_0_0 && TJHelper::is_json5_whitespace(c))
        {
          source++;
          break;
        }

        if (nullptr != value_found)
        {
          if (value_found->is_comment())
          {
            delete value_found;
            value_found = nullptr;
          }
          else
          {
            // Error: Unexpected multiple JSON values in root.
            delete value_found;
            parse_result.assign_exception_message_and_throw(source, "Unexpected multiple JSON values in root.");
            return nullptr;
          }
        }

        // try and look for the value
        value_start = source;
        value_found = TJHelper::try_read_Value(source, parse_result);
        if (nullptr == value_found)
        {
          // there was an issue trying to parse.
          TJASSERT(parse_result.has_exception_message());
          parse_result.throw_if_exception();
          return nullptr;
        }
        break;
      }
    }

    if (value_found != nullptr && value_found->is_comment())
    {
      parse_result.assign_exception_message(source, TJCHARPREFIX("A JSON text cannot contain only a comment."));
      delete value_found;
      value_found = nullptr;

      parse_result.throw_if_exception();
      return nullptr;
    }

    if (value_found == nullptr)
    {
      parse_result.assign_exception_message_and_throw(source, "The JSON text is empty or contains no value.");
      return nullptr;
    }

    if (parse_options.specification == parse_options::rfc4627 && !parse_result.has_exception_message())
    {
      if (!value_found->is_array() && !value_found->is_object())
      {
        delete value_found;

        // throw if the options want us to, otherwise return null.
        // error: RFC 4627: A JSON text must be either an object or an array.
        parse_result.assign_exception_message_and_throw(value_start, "RFC 4627: A JSON text must be either an object or an array.");
        return nullptr;
      }
    }

    // return if we found anything.
    parse_result.throw_if_exception();
    return value_found;
  }

  /// <summary>
  /// Write a value to a file.
  /// </summary>
  /// <param name="file_path">The path of the file.</param>
  /// <param name="root">the value we are writing</param>
  /// <param name="write_options">The options we will be using to write</param>
  /// <returns></returns>
  bool TJ::internal_write_file(const TJCHAR* file_path, const TJValue& root, const write_options& write_options)
  {
    WriteResult write_result(write_options);

    //  create the json first before we open anything.
    auto json = root.dump(write_result.options().write_formatting);
    if (nullptr == json)
    {
      write_result.assign_exception_message_and_throw("Unable to dump the json.");
      return false;
    }

    // Allocate temporary file path
    auto file_path_length = TJHelper::string_length(file_path);
    auto journal_suffix = TJCHARPREFIX("-journal");
    auto journal_length = TJHelper::string_length(journal_suffix);
    TJCHAR* tmp_file_path = new TJCHAR[file_path_length + journal_length + 1];
    TJHelper::copy_string(file_path, tmp_file_path, file_path_length);
    TJHelper::copy_string(journal_suffix, tmp_file_path + file_path_length, journal_length);
    tmp_file_path[file_path_length + journal_length] = TJ_NULL_TERMINATOR;

    //  try and open the temporary file using C-style FILE* for direct OS sync access
    FILE* outFile = std::fopen((const char*)tmp_file_path, "wb");
    if (!outFile)
    {
      delete[] tmp_file_path;
      write_result.assign_exception_message_and_throw("Unable to open file for writing.");
      return false;
    }

    if (write_result.options().byte_order_mark == write_options::utf8)
    {
      char utf8_marker[3]{ TJ_UTF8_BOM0, TJ_UTF8_BOM1, TJ_UTF8_BOM2 };
      if (std::fwrite(utf8_marker, 1, 3, outFile) != 3)
      {
        std::fclose(outFile);
        delete[] tmp_file_path;
        write_result.assign_exception_message_and_throw("Unable to write UTF-8 BOM.");
        return false;
      }
    }

    auto length = TJHelper::string_length(json);
    if (std::fwrite(json, sizeof(TJCHAR), length, outFile) != length)
    {
      std::fclose(outFile);
      delete[] tmp_file_path;
      write_result.assign_exception_message_and_throw("Unable to write to file.");
      return false;
    }

    // Flush C-runtime buffers to the OS
    if (std::fflush(outFile) != 0)
    {
      std::fclose(outFile);
      delete[] tmp_file_path;
      write_result.assign_exception_message_and_throw("Unable to flush the C-runtime buffer.");
      return false;
    }

    // Force the OS to flush its buffers to physical disk (Hardware Sync)
    int fd = -1;
#if defined(_WIN32)
    fd = _fileno(outFile);
    if (fd != -1 && _commit(fd) != 0)
    {
      // Optional: log error if sync fails
    }
#else
    fd = fileno(outFile);
    if (fd != -1)
    {
#if defined(__APPLE__)
      // macOS specific: ensures data is physically written to the drive
      if (fcntl(fd, F_FULLFSYNC) == -1) { /* handle error if critical */ }
#else
      // General POSIX
      if (fsync(fd) == -1) { /* handle error if critical */ }
#endif
    }
#endif

    if (std::fclose(outFile) != 0)
    {
      delete[] tmp_file_path;
      write_result.assign_exception_message_and_throw("Unable to close the file.");
      return false;
    }

    // Atomic replace
    std::remove((const char*)file_path);
    if (std::rename((const char*)tmp_file_path, (const char*)file_path) != 0)
    {
      delete[] tmp_file_path;
      write_result.assign_exception_message_and_throw("Unable to atomically rename the temporary file to the target file path.");
      return false;
    }

    delete[] tmp_file_path;
    return true;
  }

  ///////////////////////////////////////
  /// TJMember
  TJMember::TJMember(const TJMember& src) :
    TJMember(src._string, src._value, src._parse_options)
  {
  }

  TJMember::TJMember(TJMember&& src) noexcept :
    _string(src._string),
    _value(src._value),
    _parse_options(std::move(src._parse_options))
  {
    src._string = nullptr;
    src._value = nullptr;
  }

  TJMember& TJMember::operator=(const TJMember& src)
  {
    if (this != &src)
    {
      free_string();
      free_value();
      if (src._string != nullptr)
      {
        const auto& length = TJHelper::string_length(src._string);
        _string = new TJCHAR[length + 1];
        TJHelper::copy_string(src._string, _string, length);
      }
      if (src._value != nullptr)
      {
        _value = src._value->clone();
      }
      _parse_options = src._parse_options;
    }
    return *this;
  }

  TJMember& TJMember::operator=(TJMember&& src) noexcept
  {
    if (this != &src)
    {
      free_string();
      free_value();
      _string = src._string;
      _value = src._value;
      _parse_options = std::move(src._parse_options);
      src._string = nullptr;
      src._value = nullptr;
    }
    return *this;
  }

  TJMember::TJMember(const TJCHAR* string, const TJValue* value, const parse_options& options) :
    _string(nullptr),
    _value(nullptr),
    _parse_options(options)
  {
    if (string != nullptr)
    {
      const auto& length = TJHelper::string_length(string);
      _string = new TJCHAR[length + 1];
      TJHelper::copy_string(string, _string, length);
    }
    if (value != nullptr)
    {
      _value = value->clone();
    }
  }

  /// <summary>
  /// Move a value to the member
  /// </summary>
  void TJMember::move_value(TJValue*& value)
  {
    if (_value != nullptr)
    {
      delete _value;
    }
    _value = value;
    value = nullptr;
  }

  TJMember* TJMember::move(TJCHAR*& string, TJValue*& value, const parse_options& options)
  {
    auto member = new TJMember(nullptr, nullptr, options);
    member->_string = string;
    member->_value = value;

    value = nullptr;
    string = nullptr;
    return member;
  }

  TJMember::~TJMember()
  {
    free_string();
    free_value();
  }

  const TJCHAR* TJMember::name() const
  {
    return _string;
  }

  const TJValue* TJMember::value() const
  {
    return _value;
  }

  TJValue* TJMember::value()
  {
    return _value;
  }

  void TJMember::free_string()
  {
    if (nullptr != _string)
    {
      delete[] _string;
    }
    _string = nullptr;
  }

  const TJMember& TJMember::null_member()
  {
    static const TJMember member(nullptr, &TJValue::null_value());
    return member;
  }

  void TJMember::free_value()
  {
    if (nullptr != _value && _value != &TJValue::null_value())
    {
      delete _value;
    }
    _value = nullptr;
  }

  ///////////////////////////////////////
  /// TJValue
  TJValue::TJValue(const parse_options& options) :
    _parse_options(options),
    _last_dump(nullptr)
  {
  }

  TJValue::TJValue(const TJValue& other) :
    _parse_options(other._parse_options),
    _last_dump(nullptr)
  {
  }

  TJValue::TJValue(TJValue&& other) noexcept :
    _parse_options(std::move(other._parse_options)),
    _last_dump(other._last_dump)
  {
    other._last_dump = nullptr;
  }

  TJValue& TJValue::operator=(const TJValue& other)
  {
    if (this != &other)
    {
      free_last_dump();
      _parse_options = other._parse_options;
    }
    return *this;
  }

  TJValue& TJValue::operator=(TJValue&& other) noexcept
  {
    if (this != &other)
    {
      free_last_dump();
      _last_dump = other._last_dump;
      _parse_options = std::move(other._parse_options);
      other._last_dump = nullptr;
    }
    return *this;
  }

  TJValue::~TJValue()
  {
    free_last_dump();
  }

  void TJValue::free_last_dump()  const
  {
    if (nullptr != _last_dump)
    {
      delete[] _last_dump;
      _last_dump = nullptr;
    }
  }

  /// <summary>
  /// Allow each derived class to create a copy of itself.
  /// </summary>
  /// <returns></returns>
  TJValue* TJValue::clone() const
  {
    return internal_clone();
  }

  void TJValue::set_parse_options(const parse_options& options)
  {
    _parse_options = options;
  }

  const TJValue& TJValue::null_value()
  {
    static const TJValueNull val;
    return val;
  }

  const TJValue& TJValue::operator[](const TJCHAR* key) const
  {
    if (is_object())
    {
      const TJValueObject* obj = static_cast<const TJValueObject*>(this);
      const TJValue* val = obj->try_get_value(key);
      if (val != nullptr)
      {
        return *val;
      }
    }

    if (_parse_options.throw_exception)
    {
      throw TJParseException("Key not found");
    }

    return null_value();
  }

#if TJ_INCLUDE_STD_STRING == 1
  const TJValue& TJValue::operator[](const std::string& key) const
  {
    return (*this)[key.c_str()];
  }
#endif

  void TJValueObject::set_parse_options(const parse_options& options)
  {
    TJValue::set_parse_options(options);
    if (nullptr != _members)
    {
      for (unsigned int i = 0; i < _members->size(); ++i)
      {
        auto m = _members->at(i);
        if (nullptr != m && nullptr != m->_value)
        {
          m->_parse_options = options;
          m->_value->set_parse_options(options);
        }
      }
    }
  }

  void TJValueArray::set_parse_options(const parse_options& options)
  {
    TJValue::set_parse_options(options);
    if (nullptr != _values)
    {
      for (unsigned int i = 0; i < _values->size(); ++i)
      {
        auto v = _values->at(i);
        if (nullptr != v)
        {
          v->set_parse_options(options);
        }
      }
    }
  }

  bool TJValue::is_object() const
  {
    return false;
  }

  bool TJValue::is_array() const
  {
    return false;
  }

  bool TJValue::is_string() const
  {
    return false;
  }

  bool TJValue::is_number() const
  {
    return false;
  }

  bool TJValue::is_true() const
  {
    return false;
  }

  bool TJValue::is_false() const
  {
    return false;
  }

  bool TJValue::is_null() const
  {
    return false;
  }

  bool TJValue::is_comment() const
  {
    return false;
  }

  bool TJValue::is_numeric(bool /*strict*/) const
  {
    return false;
  }

  const TJCHAR* TJValue::dump(formatting formatting, const TJCHAR* indent) const
  {
    free_last_dump();
    switch (formatting)
    {
    case formatting::minify:
    {
      internal_dump_configuration configuration(formatting, nullptr,
        TJCHARPREFIX(","),
        TJCHARPREFIX(":"),
        TJCHARPREFIX("\""),
        TJCHARPREFIX("\""), nullptr, true);
      internal_dump(configuration, nullptr);
      if (configuration._has_error)
      {
        delete[] configuration._buffer;
        return nullptr;
      }
      _last_dump = configuration._buffer;
    }
    break;
    case formatting::indented:
    {
      internal_dump_configuration configuration(formatting, indent,
        TJCHARPREFIX(","),
        TJCHARPREFIX(": "),
        TJCHARPREFIX("\""),
        TJCHARPREFIX("\""),
        TJCHARPREFIX("\n"), true);
      internal_dump(configuration, nullptr);
      if (configuration._has_error)
      {
        delete[] configuration._buffer;
        return nullptr;
      }
      _last_dump = configuration._buffer;
    }
    break;
    }
    return _last_dump;
  }

  const TJCHAR* TJValue::dump_string() const
  {
    free_last_dump();
    internal_dump_configuration configuration(formatting::minify, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, false);
    internal_dump(configuration, nullptr);
    if (configuration._has_error)
    {
      delete[] configuration._buffer;
      return nullptr;
    }
    _last_dump = configuration._buffer;
    return _last_dump;
  }

  int TJValue::internal_size() const
  {
    // default just one value
    return 1;
  }
  const TJValue& TJValue::internal_at(int index) const
  {
    (void)index;
    // default just one value
    return *this;
  }

  TJValue& TJValue::internal_at(int index)
  {
    (void)index;
    // default just one value
    return *this;
  }

  bool TJValue::get_boolean() const
  {
    const auto* boolean_object = dynamic_cast<const TJValueBoolean*>(this);
    if (nullptr != boolean_object)
    {
      return boolean_object->is_true();
    }

    if (_parse_options.strict)
    {
      ParseResult _parse_result(_parse_options);
      _parse_result.assign_exception_message_and_throw("The value is not a boolean!");
    }

    auto null_object = dynamic_cast<const TJValueNull*>(this);
    if (nullptr != null_object)
    {
      return false;
    }
    auto string_object = dynamic_cast<const TJValueString*>(this);
    if (nullptr != string_object)
    {
      ParseResult _parse_result_str(_parse_options);
      _parse_result_str.assign_exception_message_and_throw("String cannot be converteed to boolean!");
    }
    if (!is_number())
    {
      return false;
    }
    auto number = static_cast<const TJValueNumber*>(this);
    return number->get_number() != 0;
  }

  long double TJValue::get_raw_float() const
  {
    auto number_object = dynamic_cast<const TJValueNumber*>(this);
    if (nullptr != number_object)
    {
      return number_object->get_float();
    }

    if (_parse_options.strict)
    {
      ParseResult _parse_result(_parse_options);
      _parse_result.assign_exception_message_and_throw("The value is not a number!");
    }

    auto null_object = dynamic_cast<const TJValueNull*>(this);
    if (nullptr != null_object)
    {
      return 0.0;
    }
    auto string_object = dynamic_cast<const TJValueString*>(this);
    if (nullptr != string_object)
    {
      ParseResult _parse_result_str(_parse_options);
      _parse_result_str.assign_exception_message_and_throw("String cannot be converteed to number!");
    }
    auto boolean_object = dynamic_cast<const TJValueBoolean*>(this);
    if (nullptr != boolean_object)
    {
      return boolean_object->is_true() ? 1.0 : 0.0;
    }
    return 0.0;
  }

  long long TJValue::get_raw_number() const
  {
    auto number_object = dynamic_cast<const TJValueNumber*>(this);
    if (nullptr != number_object)
    {
      return number_object->get_number();
    }

    if (_parse_options.strict)
    {
      ParseResult _parse_result(_parse_options);
      _parse_result.assign_exception_message_and_throw("The value is not a number!");
    }

    auto null_object = dynamic_cast<const TJValueNull*>(this);
    if (nullptr != null_object)
    {
      return 0;
    }
    auto string_object = dynamic_cast<const TJValueString*>(this);
    if (nullptr != string_object)
    {
      ParseResult _parse_result_str(_parse_options);
      _parse_result_str.assign_exception_message_and_throw("String cannot be converteed to number!");
    }

    auto boolean_object = dynamic_cast<const TJValueBoolean*>(this);
    if (nullptr != boolean_object)
    {
      return boolean_object->is_true() ? 1 : 0;
    }
    return 0;
  }

  std::vector<long double> TJValue::get_raw_floats() const
  {
    auto array_object = dynamic_cast<const TJValueArray*>(this);
    if (nullptr != array_object)
    {
      return array_object->get_floats();
    }

    // not an array then so return what we have.
    return { get_raw_float() };
  }

  std::vector<long long> TJValue::get_raw_numbers() const
  {
    auto array_object = dynamic_cast<const TJValueArray*>(this);
    if (nullptr != array_object)
    {
      return array_object->get_numbers();
    }

    // not an array then so return what we have.
    return { get_raw_number() };
  }

  const TJCHAR* TJValue::get_string() const
  {
    auto string_object = dynamic_cast<const TJValueString*>(this);
    if (nullptr != string_object)
    {
      return string_object->raw_value();
    }

    if (_parse_options.strict)
    {
      ParseResult _parse_result(_parse_options);
      _parse_result.assign_exception_message_and_throw("The value is not a string!");
    }

    const auto* boolean_object = dynamic_cast<const TJValueBoolean*>(this);
    if (nullptr != boolean_object)
    {
      return boolean_object->is_true() ? TJCHARPREFIX("true") : TJCHARPREFIX("false");
    }
    auto null_object = dynamic_cast<const TJValueNull*>(this);
    if (nullptr != null_object)
    {
      return TJCHARPREFIX("null");
    }

    if (is_array() || is_object())
    {
      ParseResult _parse_result_obj(_parse_options);
      _parse_result_obj.assign_exception_message_and_throw("Arrays and objects cannot be converteed to string!");
    }
    auto number = static_cast<const TJValueNumber*>(this);
    return number->dump_string();
  }

  ///////////////////////////////////////
  /// TJValue string
  TJValueString::TJValueString(const TJCHAR* value, const parse_options& options) :
    TJValue(options),
    _value(nullptr)
  {
    if (value != nullptr)
    {
      const auto& length = TJHelper::string_length(value);
      _value = new TJCHAR[length + 1];
      TJHelper::copy_string(value, _value, length);
    }
  }

  TJValueString::TJValueString(const TJValueString& other) :
    TJValue(other),
    _value(nullptr)
  {
    if (other._value != nullptr)
    {
      const auto& length = TJHelper::string_length(other._value);
      _value = new TJCHAR[length + 1];
      TJHelper::copy_string(other._value, _value, length);
    }
  }

  TJValueString::TJValueString(TJValueString&& other) noexcept :
    TJValue(std::move(other)),
    _value(other._value)
  {
    other._value = nullptr;
  }

  TJValueString& TJValueString::operator=(const TJValueString& other)
  {
    if (this != &other)
    {
      TJValue::operator=(other);
      free_value();
      if (other._value != nullptr)
      {
        const auto& length = TJHelper::string_length(other._value);
        _value = new TJCHAR[length + 1];
        TJHelper::copy_string(other._value, _value, length);
      }
    }
    return *this;
  }

  TJValueString& TJValueString::operator=(TJValueString&& other) noexcept
  {
    if (this != &other)
    {
      TJValue::operator=(std::move(other));
      free_value();
      _value = other._value;
      other._value = nullptr;
    }
    return *this;
  }

  TJValueString::~TJValueString()
  {
    free_value();
  }

  TJValueString* TJValueString::move(TJCHAR*& value, const parse_options& options)
  {
    auto string = new TJValueString(nullptr, options);
    string->_value = value;
    value = nullptr;
    return string;
  }

  /// <summary>
  /// Allow each derived class to create a copy of itself.
  /// </summary>
  /// <returns></returns>
  TJValue* TJValueString::internal_clone() const
  {
    return new TJValueString(*this);
  }

  void TJValueString::internal_dump(internal_dump_configuration& configuration, const TJCHAR* current_indent) const
  {
    //  unused
    (void)current_indent;

    // add the quote, (if we have one)
    if (!TJHelper::add_string_to_string(configuration._value_quote, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
    {
      configuration._has_error = true;
      return;
    }
    if (nullptr == _value)
    {
      if (!TJHelper::add_string_to_string(TJCHARPREFIX(""), configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
      {
        configuration._has_error = true;
        return;
      }
    }
    else if (configuration._escape_special_characters)
    {
      const TJCHAR* p = _value;
      while (*p != TJ_NULL_TERMINATOR)
      {
        bool success = true;
        switch (*p)
        {
        case TJ_ESCAPE_QUOTATION: // % x22 / ; "    quotation mark  U+0022
          success = TJHelper::add_string_to_string(TJCHARPREFIX("\\\""), configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length);
          break;

        case TJ_ESCAPE_REVERSE_SOLIDUS: // % x5C / ; \    reverse solidus U + 005C
          success = TJHelper::add_string_to_string(TJCHARPREFIX("\\\\"), configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length);
          break;

        case TJ_ESCAPE_SOLIDUS: // % x2F / ; / solidus         U + 002F
          success = TJHelper::add_string_to_string(TJCHARPREFIX("\\/"), configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length);
          break;

        case TJ_ESCAPE_BACKSPACE: // % x62 / ; b    backspace       U + 0008
          success = TJHelper::add_string_to_string(TJCHARPREFIX("\\b"), configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length);
          break;

        case TJ_ESCAPE_FORM_FEED: // % x66 / ; f    form feed       U + 000C
          success = TJHelper::add_string_to_string(TJCHARPREFIX("\\f"), configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length);
          break;

        case TJ_ESCAPE_LINE_FEED:  // % x6E / ; n    line feed       U + 000A
          success = TJHelper::add_string_to_string(TJCHARPREFIX("\\n"), configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length);
          break;

        case TJ_ESCAPE_CARRIAGE_RETURN:  // % x72 / ; r    carriage return U + 000D
          success = TJHelper::add_string_to_string(TJCHARPREFIX("\\r"), configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length);
          break;

        case TJ_ESCAPE_TAB:  // % x74 / ; t    tab             U + 0009
          success = TJHelper::add_string_to_string(TJCHARPREFIX("\\t"), configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length);
          break;

        default:
          success = TJHelper::add_char_to_string(*p, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length);
          break;
        }
        if (!success)
        {
          configuration._has_error = true;
          return;
        }
        ++p;
      }
    }
    else
    {
      if (!TJHelper::add_string_to_string(_value, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
      {
        configuration._has_error = true;
        return;
      }
    }

    // then close the quote, (if we have one)
    if (!TJHelper::add_string_to_string(configuration._value_quote, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
    {
      configuration._has_error = true;
    }
  }

  bool TJValueString::is_string() const
  {
    return true;
  }

  bool TJValueString::is_numeric(bool strict) const
  {
    if (strict)
    {
      return false;
    }

    const TJCHAR* s = raw_value();
    if (!s || *s == TJ_NULL_TERMINATOR)
    {
      return false;
    }

    bool has_digit = false;
    bool has_decimal = false;
    bool has_exponent = false;

    if (*s == '+' || *s == '-')
    {
      s++;
    }

    while (*s != TJ_NULL_TERMINATOR)
    {
      if (*s >= '0' && *s <= '9')
      {
        has_digit = true;
      }
      else if (*s == '.')
      {
        if (has_decimal || has_exponent)
        {
          return false;
        }
        has_decimal = true;
      }
      else if (*s == 'e' || *s == 'E')
      {
        if (has_exponent || !has_digit)
        {
          return false;
        }
        has_exponent = true;

        // the exponent must have at least one digit of its own, ("1e" and "1e+" are not numbers).
        has_digit = false;
        if (*(s + 1) == '+' || *(s + 1) == '-')
        {
          s++;
        }
      }
      else
      {
        return false;
      }
      s++;
    }
    return has_digit;
  }

  void TJValueString::free_value()
  {
    if (nullptr != _value)
    {
      delete[] _value;
    }
    _value = nullptr;
  }

  const TJCHAR* TJValueString::raw_value() const
  {
    return _value == nullptr ? TJCHARPREFIX("") : _value;
  }


  ///////////////////////////////////////
  /// TJValue true
  TJValueBoolean::TJValueBoolean(bool is_true, const parse_options& options) :
    TJValue(options),
    _is_true(is_true)
  {
  }

  TJValueBoolean::TJValueBoolean(const TJValueBoolean& other) :
    TJValue(other),
    _is_true(other._is_true)
  {
  }

  TJValueBoolean::TJValueBoolean(TJValueBoolean&& other) noexcept :
    TJValue(std::move(other)),
    _is_true(other._is_true)
  {
  }

  TJValueBoolean& TJValueBoolean::operator=(const TJValueBoolean& other)
  {
    if (this != &other)
    {
      TJValue::operator=(other);
      _is_true = other._is_true;
    }
    return *this;
  }

  TJValueBoolean& TJValueBoolean::operator=(TJValueBoolean&& other) noexcept
  {
    if (this != &other)
    {
      TJValue::operator=(std::move(other));
      _is_true = other._is_true;
    }
    return *this;
  }

  /// <summary>
  /// Allow each derived class to create a copy of itself.
  /// </summary>
  /// <returns></returns>
  TJValue* TJValueBoolean::internal_clone() const
  {
    return new TJValueBoolean(*this);
  }

  void TJValueBoolean::internal_dump(internal_dump_configuration& configuration, const TJCHAR* current_indent) const
  {
    //  unused
    (void)current_indent;

    // then the word we are after
    if (!TJHelper::add_string_to_string(_is_true ? TJCHARPREFIX("true") : TJCHARPREFIX("false"), configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
    {
      configuration._has_error = true;
    }
  }

  bool TJValueBoolean::is_true() const
  {
    return _is_true;
  }

  bool TJValueBoolean::is_false() const
  {
    return !_is_true;
  }

  bool TJValueBoolean::is_numeric(bool /*strict*/) const
  {
    return false;
  }

  ///////////////////////////////////////
  /// TJValue null
  TJValueNull::TJValueNull(const parse_options& options) :
    TJValue(options)
  {
  }

  TJValueNull::TJValueNull(const TJValueNull& other) :
    TJValue(other)
  {
  }

  TJValueNull::TJValueNull(TJValueNull&& other) noexcept :
    TJValue(std::move(other))
  {
  }

  TJValueNull& TJValueNull::operator=(const TJValueNull& other)
  {
    if (this != &other)
    {
      TJValue::operator=(other);
    }
    return *this;
  }

  TJValueNull& TJValueNull::operator=(TJValueNull&& other) noexcept
  {
    if (this != &other)
    {
      TJValue::operator=(std::move(other));
    }
    return *this;
  }

  /// <summary>
  /// Allow each derived class to create a copy of itself.
  /// </summary>
  /// <returns></returns>
  TJValue* TJValueNull::internal_clone() const
  {
    return new TJValueNull(*this);
  }

  void TJValueNull::internal_dump(internal_dump_configuration& configuration, const TJCHAR* current_indent) const
  {
    //  unused
    (void)current_indent;

    // then the word we are after
    if (!TJHelper::add_string_to_string(TJCHARPREFIX("null"), configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
    {
      configuration._has_error = true;
    }
  }

  bool TJValueNull::is_null() const
  {
    return true;
  }

  bool TJValueNull::is_numeric(bool /*strict*/) const
  {
    return false;
  }

  ///////////////////////////////////////
  /// TJValueObject
  TJValueObject::TJValueObject(const parse_options& options) :
    TJValue(options),
    TJNumberedValues(),
    _members(nullptr)
  {
  }

  TJValueObject::TJValueObject(const TJValueObject& other) :
    TJValue(other),
    TJNumberedValues(other),
    _members(nullptr)
  {
    if (other._members != nullptr)
    {
      _members = new TJDICTIONARY();
#if TJ_INCLUDE_STDVECTOR == 1
      for (const auto& member : *other._members)
      {
        _members->push_back(new TJMember(*member));
      }
#else
      auto size = other._members->size();
      for (unsigned int i = 0; i < size; ++i)
      {
        const auto& member = other._members->at(i);
        _members->set(new TJMember(*member), _parse_options);
      }
#endif
    }
  }

  TJValueObject::TJValueObject(TJValueObject&& other) noexcept :
    TJValue(std::move(other)),
    TJNumberedValues(std::move(other)),
    _members(other._members)
  {
    other._members = nullptr;
  }

  TJValueObject& TJValueObject::operator=(const TJValueObject& other)
  {
    if (this != &other)
    {
      TJValue::operator=(other);
      TJNumberedValues::operator=(other);
      free_members();
      if (other._members != nullptr)
      {
        _members = new TJDICTIONARY();
#if TJ_INCLUDE_STDVECTOR == 1
        for (const auto& member : *other._members)
        {
          _members->push_back(new TJMember(*member));
        }
#else
        auto size = other._members->size();
        for (unsigned int i = 0; i < size; ++i)
        {
          const auto& member = other._members->at(i);
          _members->set(new TJMember(*member), _parse_options);
        }
#endif
      }
    }
    return *this;
  }

  TJValueObject& TJValueObject::operator=(TJValueObject&& other) noexcept
  {
    if (this != &other)
    {
      TJValue::operator=(std::move(other));
      TJNumberedValues::operator=(std::move(other)),
      free_members();
      _members = other._members;
      other._members = nullptr;
    }
    return *this;
  }

  TJValueObject::~TJValueObject()
  {
    free_members();
  }

  /// <summary>
  /// Pop a value out of the list of items
  /// </summary>
  /// <param name="key"></param>
  void TJValueObject::pop(const TJCHAR* key)
  {
    if (nullptr == _members)
    {
      return;
    }
#if TJ_INCLUDE_STDVECTOR == 1
    auto it = std::find_if(_members->begin(), _members->end(), [&](TJMember* value) {
      return TJHelper::are_same(key, value->name(), true);
      });
    if (it != _members->end())
    {
      delete* it;
      _members->erase(it);
    }
#else
    _members->pop(key);
#endif
    TJNumberedValues::reset_number_of_items();
  }

  /// <summary>
  /// Set the value of a string.
  /// </summary>
  /// <param name="key"></param>
  /// <param name="value"></param>
  /// <returns></returns>
  void TJValueObject::set_string(const TJCHAR* key, const char* value)
  {
    if (nullptr == _members)
    {
      _members = new TJDICTIONARY();
    }

    auto member = new TJMember(key, nullptr, _parse_options);
    TJValue* value_string = new TJValueString(value, _parse_options);
    member->move_value(value_string);
    move_member_to_members(member);
  }

  /// <summary>
  /// Set the value to null.
  /// </summary>
  /// <param name="key"></param>
  /// <returns></returns>
  void TJValueObject::set_null(const TJCHAR* key)
  {
    if (nullptr == _members)
    {
      _members = new TJDICTIONARY();
    }

    auto member = new TJMember(key, nullptr, _parse_options);
    TJValue* value_null = new TJValueNull(_parse_options);
    member->move_value(value_null);
    move_member_to_members(member);
  }

  /// <summary>
  /// Set the value of a ... value
  /// </summary>
  /// <param name="key"></param>
  /// <param name="value"></param>
  /// <returns></returns>
  void TJValueObject::set(const TJCHAR* key, const TJValue* value)
  {
    if (nullptr == _members)
    {
      _members = new TJDICTIONARY();
    }

    auto member = new TJMember(key, nullptr, _parse_options);
    auto clone = value->clone();
    member->move_value(clone);
    move_member_to_members(member);
  }

  /// <summary>
  /// Set the value of a number
  /// </summary>
  /// <param name="key"></param>
  /// <param name="value"></param>
  /// <returns></returns>
  void TJValueObject::set_number(const TJCHAR* key, long long value)
  {
    if (nullptr == _members)
    {
      _members = new TJDICTIONARY();
    }

    auto member = new TJMember(key, nullptr, _parse_options);
    TJValue* value_int = new TJValueNumberInt(value, _parse_options);
    member->move_value(value_int);
    move_member_to_members(member);
  }

  /// <summary>
  /// Set the value of a number
  /// </summary>
  /// <param name="key"></param>
  /// <param name="value"></param>
  /// <returns></returns>
  void TJValueObject::set_float(const TJCHAR* key, long double value)
  {
    if (nullptr == _members)
    {
      _members = new TJDICTIONARY();
    }

    auto member = new TJMember(key, nullptr, _parse_options);
    TJValue* value_number = TJHelper::try_create_number_from_float(value, _parse_options);
    member->move_value(value_number);
    move_member_to_members(member);
  }

  /// <summary>
  /// Set the value a boolean
  /// </summary>
  /// <param name="key"></param>
  /// <param name="value"></param>
  /// <returns></returns>
  void TJValueObject::set_boolean(const TJCHAR* key, bool value)
  {
    if (nullptr == _members)
    {
      _members = new TJDICTIONARY();
    }

    auto member = new TJMember(key, nullptr, _parse_options);
    TJValue* value_boolean = new TJValueBoolean(value, _parse_options);
    member->move_value(value_boolean);
    move_member_to_members(member);
  }

  TJValueObject* TJValueObject::move(TJDICTIONARY*& members, const parse_options& options)
  {
    auto object = new TJValueObject(options);
    object->_members = members;
    members = nullptr;
    return object;
  }

  void TJValueObject::raise_key_not_found(const TJCHAR* key, bool is_strict) const
  {
    if (is_strict)
    {
      raise_key_not_found(key, parse_options::message_type::fatal);
    }
    else
    {
      raise_key_not_found(key, parse_options::message_type::warning);
    }
  }

  void TJValueObject::raise_key_not_found(const TJCHAR* key, parse_options::message_type type) const
  {
    if (key == nullptr)
    {
      return;
    }
    int key_len = 0;
    while (key[key_len] != 0)
    {
      key_len++;
    }
    int total_len = 9 + key_len + 17;
    TJCHAR* msg = new TJCHAR[total_len + 1];

    const TJCHAR* prefix = TJCHARPREFIX("The key '");
    for (int i = 0; i < 9; ++i)
    {
      msg[i] = prefix[i];
    }

    for (int i = 0; i < key_len; ++i)
    {
      msg[9 + i] = key[i];
    }

    const TJCHAR* suffix = TJCHARPREFIX("' was not found!");
    for (int i = 0; i < 17; ++i)
    {
      msg[9 + key_len + i] = suffix[i];
    }

    msg[total_len] = 0;

    if (type == parse_options::message_type::fatal)
    {
      _parse_options.callback_function(parse_options::message_type::fatal, msg, -1, -1);
      if (_parse_options.throw_exception)
      {
#if TJ_USE_CHAR == 1
        TJParseException ex(msg);
        delete[] msg;
        throw ex;
#else
        delete[] msg;
        throw TJParseException("The key was not found!");
#endif
      }
    }
    else
    {
      _parse_options.callback_function(type, msg, -1, -1);
    }

    delete[] msg;
  }

  Optional<long double> TJValueObject::get_raw_float(const TJCHAR* key, bool case_sensitive) const
  {
    auto value = try_get_value(key, case_sensitive);
    if (nullptr == value)
    {
      raise_key_not_found(key, _parse_options.strict);
      return Optional<long double>();
    }
    return Optional<long double>(value->get_raw_float());
  }

  Optional<long long> TJValueObject::get_raw_number(const TJCHAR* key, bool case_sensitive) const
  {
    auto value = try_get_value(key, case_sensitive);
    if (nullptr == value)
    {
      raise_key_not_found(key, _parse_options.strict);
      return Optional<long long>();
    }
    return Optional<long long>(value->get_raw_number());
  }

  Optional<std::vector<long double>> TJValueObject::get_raw_floats(const TJCHAR* key, bool case_sensitive) const
  {
    auto value = try_get_value(key, case_sensitive);
    if (nullptr == value)
    {
      raise_key_not_found(key, _parse_options.strict);
      return Optional<std::vector<long double>>();
    }
    return Optional<std::vector<long double>>(value->get_raw_floats());
  }

  Optional<std::vector<long long>> TJValueObject::get_raw_numbers(const TJCHAR* key, bool case_sensitive) const
  {
    auto value = try_get_value(key, case_sensitive);
    if (nullptr == value)
    {
      raise_key_not_found(key, _parse_options.strict);
      return Optional<std::vector<long long>>();
    }
    return Optional<std::vector<long long>>(value->get_raw_numbers());
  }

  const TJCHAR* TJValueObject::get_string(const TJCHAR* key, bool case_sensitive) const
  {
    auto value = try_get_value(key, case_sensitive);
    if (nullptr == value)
    {
      raise_key_not_found(key, _parse_options.strict);
      return TJCHARPREFIX("");
    }
    return value->get_string();
  }

  bool TJValueObject::get_boolean(const TJCHAR* key, bool case_sensitive) const
  {
    auto value = try_get_value(key, case_sensitive);
    if (nullptr == value)
    {
      raise_key_not_found(key, _parse_options.strict);
      return false;
    }
    return value->get_boolean();
  }

  void TJValueObject::set_raw_floats(const TJCHAR* key, const std::vector<long double>& values)
  {
    if (nullptr == _members)
    {
      _members = new TJDICTIONARY();
    }

    auto member = new TJMember(key, nullptr, _parse_options);
    TJValue* value_array = new TJValueArray(_parse_options);
    auto array = reinterpret_cast<TJValueArray*>(value_array);
    for (const auto& value : values)
    {
      array->add_float(value);
    }
    member->move_value(value_array);
    move_member_to_members(member);
  }

  void TJValueObject::set_raw_numbers(const TJCHAR* key, const std::vector<long long>& values)
  {
    if (nullptr == _members)
    {
      _members = new TJDICTIONARY();
    }

    auto member = new TJMember(key, nullptr, _parse_options);
    TJValue* value_array = new TJValueArray(_parse_options);
    auto array = reinterpret_cast<TJValueArray*>(value_array);
    for (const auto& value : values)
    {
      array->add_number(value);
    }
    member->move_value(value_array);
    move_member_to_members(member);
  }


  /// <summary>
  /// Allow each derived class to create a copy of itself.
  /// </summary>
  /// <returns></returns>
  TJValue* TJValueObject::internal_clone() const
  {
    auto object = new TJValueObject(_parse_options);
    if (_members != nullptr)
    {
      auto members = new TJDICTIONARY();
#if TJ_INCLUDE_STDVECTOR == 1
      for (const auto& member : *_members)
      {
        members->push_back(new TJMember(*member));
      }
#else
      auto size = _members->size();
      for (unsigned int i = 0; i < size; ++i)
      {
        const auto& member = _members->at(i);
        members->set(new TJMember(*member), _parse_options);
      }
#endif
      object->_members = members;
    }
    return object;
  }

  int TJValueObject::internal_size() const
  {
    return get_number_of_items();
  }

  const TJValue& TJValueObject::internal_at(int index) const
  {
    return *(at(index))->value();
  }

  TJValue& TJValueObject::internal_at(int index)
  {
    return *(at(index))->value();
  }

  void TJValueObject::internal_dump(internal_dump_configuration& configuration, const TJCHAR* current_indent) const
  {
    // open it
    if (!TJHelper::add_char_to_string('{', configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
    {
      configuration._has_error = true;
      return;
    }

    auto number_of_elements = get_number_of_elements();
    if (number_of_elements > 0)
    {
      // only return if we have data.
      if (configuration._formatting == formatting::indented)
      {
        if (!TJHelper::add_char_to_string(TJ_ESCAPE_LINE_FEED, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
        {
          configuration._has_error = true;
          return;
        }
      }

      int inner_buffer_pos = 0;
      int inner_buffer_max_length = 0;
      TJCHAR* inner_current_indent = nullptr;

      if (!TJHelper::add_string_to_string(current_indent, inner_current_indent, inner_buffer_pos, inner_buffer_max_length) ||
        !TJHelper::add_string_to_string(configuration._indent, inner_current_indent, inner_buffer_pos, inner_buffer_max_length))
      {
        delete[] inner_current_indent;
        configuration._has_error = true;
        return;
      }

#if TJ_INCLUDE_STDVECTOR == 1
      for (const auto& member : *_members)
      {
#else
      auto size = _members->size();
      for (unsigned int i = 0; i < size; ++i)
      {
        const auto& member = _members->at(i);
#endif
        if (member->value()->is_comment())
        {
          if (configuration._formatting == formatting::minify)
          {
            // skip comments when minifying
            continue;
          }

          if (!TJHelper::add_string_to_string(inner_current_indent, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
          {
            delete[] inner_current_indent;
            configuration._has_error = true;
            return;
          }

          member->value()->internal_dump(configuration, inner_current_indent);
          if (configuration._has_error)
          {
            delete[] inner_current_indent;
            return;
          }

          if (configuration._formatting == formatting::indented)
          {
            if (!TJHelper::add_char_to_string(TJ_ESCAPE_LINE_FEED, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
            {
              delete[] inner_current_indent;
              configuration._has_error = true;
              return;
            }
          }
          continue;
        }

        if (!TJHelper::add_string_to_string(inner_current_indent, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length) ||
          !TJHelper::add_string_to_string(configuration._key_quote, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length) ||
          !TJHelper::add_string_to_string(member->name(), configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length) ||
          !TJHelper::add_string_to_string(configuration._key_quote, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length) ||
          !TJHelper::add_string_to_string(configuration._key_separator, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
        {
          delete[] inner_current_indent;
          configuration._has_error = true;
          return;
        }

        member->value()->internal_dump(configuration, inner_current_indent);
        if (configuration._has_error)
        {
          delete[] inner_current_indent;
          return;
        }

        // don't add on the last item
        // we need to check if there are more NON-COMMENT items left if we are minifying
        bool more_items = false;
#if TJ_INCLUDE_STDVECTOR == 1
        auto it = std::find(_members->begin(), _members->end(), member);
        if (it != _members->end())
        {
          auto next_it = std::next(it);
          while (next_it != _members->end())
          {
            if (configuration._formatting != formatting::minify || !(*next_it)->value()->is_comment())
            {
              more_items = true;
              break;
            }
            ++next_it;
          }
        }
#else
        for (unsigned int next_i = i + 1; next_i < size; ++next_i)
        {
          if (configuration._formatting != formatting::minify || !_members->at(next_i)->value()->is_comment())
          {
            more_items = true;
            break;
          }
        }
#endif

        if (more_items)
        {
          if (!TJHelper::add_string_to_string(configuration._item_separator, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
          {
            delete[] inner_current_indent;
            configuration._has_error = true;
            return;
          }
        }
        if (configuration._formatting == formatting::indented)
        {
          if (!TJHelper::add_char_to_string(TJ_ESCAPE_LINE_FEED, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
          {
            delete[] inner_current_indent;
            configuration._has_error = true;
            return;
          }
        }
      }
      delete[] inner_current_indent;
      }
    // close it.
    if (!TJHelper::add_string_to_string(current_indent, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length) ||
      !TJHelper::add_char_to_string('}', configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
    {
      configuration._has_error = true;
    }
    }

  bool TJValueObject::is_object() const
  {
    return true;
  }

  bool TJValueObject::is_numeric(bool /*strict*/) const
  {
    return false;
  }

  unsigned int TJValueObject::get_number_of_items() const
  {
    if (_members == nullptr)
    {
      return 0;
    }
    if (TJNumberedValues::get_number_of_items() != -1)
    {
      return TJNumberedValues::get_number_of_items();
    }

    unsigned int count = 0;
#if TJ_INCLUDE_STDVECTOR == 1
    for (const auto& member : *_members)
    {
      if (!member->value()->is_comment())
      {
        count++;
      }
    }
#else
    auto size = _members->size();
    for (unsigned int i = 0; i < size; ++i)
    {
      if (!_members->at(i)->value()->is_comment())
      {
        count++;
      }
    }
#endif
    TJNumberedValues::set_number_of_items(count);
    return count;
  }

  unsigned int TJValueObject::get_number_of_elements() const
  {
    return _members == nullptr ? 0 : _members->size();
  }

  const TJMember& TJValueObject::operator [](int idx) const
  {
    const TJMember* member = at(idx);
    return member != nullptr ? *member : TJMember::null_member();
  }

  TJMember* TJValueObject::at(int idx) const
  {
    if (idx < 0)
    {
      return nullptr;
    }

    int current_idx = 0;
#if TJ_INCLUDE_STDVECTOR == 1
    if (_members == nullptr)
    {
      return nullptr;
    }
    for (auto* member : *_members)
    {
      if (!member->value()->is_comment())
      {
        if (current_idx == idx)
        {
          return member;
        }
        current_idx++;
      }
    }
#else
    if (_members == nullptr)
    {
      return nullptr;
    }
    auto size = _members->size();
    for (unsigned int i = 0; i < size; ++i)
    {
      auto* member = _members->at(i);
      if (!member->value()->is_comment())
      {
        if (current_idx == idx)
        {
          return member;
        }
        current_idx++;
      }
    }
#endif
    return nullptr;
  }

  TJMember* TJValueObject::element_at(int idx) const
  {
    if (idx < 0 || unsigned(idx) >= get_number_of_elements())
    {
      return nullptr;
    }
#if TJ_INCLUDE_STDVECTOR == 1
    return (*_members)[idx];
#else
    return _members->at(idx);
#endif
  }

  void TJValueObject::move_member_to_members(TJMember* member)
  {
    if (TJHelper::move_member_to_members(member, _members))
    {
      // there is no position in a source when the member is moved outside of parsing.
      _parse_options.callback_function(parse_options::message_type::trace, TJCHARPREFIX("Duplicate key found, overwriting."), -1, -1);
    }
    TJNumberedValues::reset_number_of_items();
  }

  void TJValueObject::free_members()
  {
    if (_members == nullptr)
    {
      return;
    }

#if TJ_INCLUDE_STDVECTOR == 1
    for (auto var : *_members)
    {
      delete var;
    }
#endif
    delete _members;
    _members = nullptr;
  }

  /// <summary>
  /// Try and get the value of this member if it exists.
  /// </summary>
  /// <param name="key"></param>
  /// <returns></returns>
  const TJValue* TJValueObject::try_get_value(const TJCHAR * key, bool case_sensitive) const
  {
    if (nullptr == key)
    {
      return nullptr;
    }
    if (nullptr == _members)
    {
      return nullptr;
    }

#if TJ_INCLUDE_STDVECTOR == 1
    auto it = std::find_if(_members->begin(), _members->end(), [&](TJMember* value) {
      return TJHelper::are_same(key, value->name(), case_sensitive);
      });

    return (it == _members->end()) ? nullptr : (*it)->value();
#else
    auto member = _members->at(key, case_sensitive);
    if (nullptr == member)
    {
      return nullptr;
    }
    return member->value();
#endif
  }

  bool TJValueObject::has_key(const TJCHAR * key, bool case_sensitive) const
  {
    return try_get_value(key, case_sensitive) != nullptr;
  }

  /// <summary>
  /// Try and get a string value, if it does not exist, then we return null.
  /// </summary>
  /// <param name="key"></param>
  /// <returns></returns>
  const TJCHAR* TJValueObject::try_get_string(const TJCHAR * key, bool case_sensitive) const
  {
    auto value = try_get_value(key, case_sensitive);
    if (nullptr == value)
    {
      raise_key_not_found(key, false);
      return nullptr;
    }

    delete[] value->_last_dump;
    internal_dump_configuration configuration(formatting::minify, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, false);
    value->internal_dump(configuration, nullptr);
    if (configuration._has_error)
    {
      return nullptr;
    }
    value->_last_dump = configuration._buffer;

    return value->_last_dump;
  }

  ///////////////////////////////////////
  /// TJValueArray
  TJValueArray::TJValueArray(const parse_options & options) :
    TJValue(options),
    TJNumberedValues(),
    _values(nullptr)
  {
  }

  TJValueArray::TJValueArray(const TJValueArray & other) :
    TJValue(other),
    TJNumberedValues(other),
    _values(nullptr)
  {
    if (other._values != nullptr)
    {
      _values = new TJLIST();
#if TJ_INCLUDE_STDVECTOR == 1
      for (const auto& value : *other._values)
      {
        _values->push_back(value->clone());
      }
#else
      auto size = other._values->size();
      for (unsigned int i = 0; i < size; ++i)
      {
        const auto& value = other._values->at(i);
        _values->add(value->clone());
      }
#endif
    }
  }

  TJValueArray::TJValueArray(TJValueArray && other) noexcept :
    TJValue(std::move(other)),
    TJNumberedValues(std::move(other)),
    _values(other._values)
  {
    other._values = nullptr;
  }

  TJValueArray& TJValueArray::operator=(const TJValueArray & other)
  {
    if (this != &other)
    {
      TJValue::operator=(other);
      TJNumberedValues::operator=(other);
      free_values();
      if (other._values != nullptr)
      {
        _values = new TJLIST();
#if TJ_INCLUDE_STDVECTOR == 1
        for (const auto& value : *other._values)
        {
          _values->push_back(value->clone());
        }
#else
        auto size = other._values->size();
        for (unsigned int i = 0; i < size; ++i)
        {
          const auto& value = other._values->at(i);
          _values->add(value->clone());
        }
#endif
      }
    }
    return *this;
  }

  TJValueArray& TJValueArray::operator=(TJValueArray && other) noexcept
  {
    if (this != &other)
    {
      TJValue::operator=(std::move(other));
      TJNumberedValues::operator=(std::move(other)),
      free_values();
      _values = other._values;
      other._values = nullptr;
    }
    return *this;
  }

  TJValueArray::~TJValueArray()
  {
    free_values();
  }

  TJValueArray* TJValueArray::move(TJLIST * &values, const parse_options & options)
  {
    auto value = new TJValueArray(options);
    value->_values = values;
    values = nullptr;
    return value;
  }

  int TJValueArray::internal_size() const
  {
    return get_number_of_items();
  }

  const TJValue& TJValueArray::internal_at(int index) const
  {
    return *(at(index));
  }

  TJValue& TJValueArray::internal_at(int index)
  {
    return *(at(index));
  }

  void TJValueArray::internal_dump(internal_dump_configuration & configuration, const TJCHAR * current_indent) const
  {
    // open it
    if (!TJHelper::add_char_to_string('[', configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
    {
      configuration._has_error = true;
      return;
    }

    auto number_of_elements = get_number_of_elements();
    if (number_of_elements > 0)
    {
      // only return if we have data.
      if (!TJHelper::add_string_to_string(configuration._new_line, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
      {
        configuration._has_error = true;
        return;
      }

      int inner_buffer_pos = 0;
      int inner_buffer_max_length = 0;
      TJCHAR* inner_current_indent = nullptr;

      if (!TJHelper::add_string_to_string(current_indent, inner_current_indent, inner_buffer_pos, inner_buffer_max_length) ||
        !TJHelper::add_string_to_string(configuration._indent, inner_current_indent, inner_buffer_pos, inner_buffer_max_length))
      {
        delete[] inner_current_indent;
        configuration._has_error = true;
        return;
      }

#if TJ_INCLUDE_STDVECTOR == 1
      for (const auto& value : *_values)
      {
#else
      auto size = _values->size();
      for (unsigned int i = 0; i < size; ++i)
      {
        const auto& value = _values->at(i);
#endif
        if (value->is_comment())
        {
          if (configuration._formatting == formatting::minify)
          {
            // skip comments when minifying
            continue;
          }

          if (!TJHelper::add_string_to_string(inner_current_indent, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
          {
            delete[] inner_current_indent;
            configuration._has_error = true;
            return;
          }

          value->internal_dump(configuration, inner_current_indent);
          if (configuration._has_error)
          {
            delete[] inner_current_indent;
            return;
          }

          if (!TJHelper::add_string_to_string(configuration._new_line, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
          {
            delete[] inner_current_indent;
            configuration._has_error = true;
            return;
          }
          continue;
        }

        if (!TJHelper::add_string_to_string(inner_current_indent, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
        {
          delete[] inner_current_indent;
          configuration._has_error = true;
          return;
        }
        value->internal_dump(configuration, inner_current_indent);
        if (configuration._has_error)
        {
          delete[] inner_current_indent;
          return;
        }

        // don't add on the last item
        // we need to check if there are more NON-COMMENT items left if we are minifying
        bool more_items = false;
#if TJ_INCLUDE_STDVECTOR == 1
        auto it = std::find(_values->begin(), _values->end(), value);
        if (it != _values->end())
        {
          auto next_it = std::next(it);
          while (next_it != _values->end())
          {
            if (configuration._formatting != formatting::minify || !(*next_it)->is_comment())
            {
              more_items = true;
              break;
            }
            ++next_it;
          }
        }
#else
        for (unsigned int next_i = i + 1; next_i < size; ++next_i)
        {
          if (configuration._formatting != formatting::minify || !_values->at(next_i)->is_comment())
          {
            more_items = true;
            break;
          }
        }
#endif

        if (more_items)
        {
          if (!TJHelper::add_string_to_string(configuration._item_separator, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
          {
            delete[] inner_current_indent;
            configuration._has_error = true;
            return;
          }
        }
        if (!TJHelper::add_string_to_string(configuration._new_line, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
        {
          delete[] inner_current_indent;
          configuration._has_error = true;
          return;
        }
      }
      delete[] inner_current_indent;
      }
    // close it.
    if (!TJHelper::add_string_to_string(current_indent, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length) ||
      !TJHelper::add_char_to_string(']', configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
    {
      configuration._has_error = true;
    }
    }

  /// <summary>
  /// Allow each derived class to create a copy of itself.
  /// </summary>
  /// <returns></returns>
  TJValue* TJValueArray::internal_clone() const
  {
    auto array = new TJValueArray(_parse_options);
    if (_values != nullptr)
    {
      auto values = new TJLIST();
#if TJ_INCLUDE_STDVECTOR == 1
      for (const auto& value : *_values)
      {
        values->push_back(value->clone());
#else
      auto size = _values->size();
      for (unsigned int i = 0; i < size; ++i)
      {
        const auto& value = _values->at(i);
        values->add(value->clone());
#endif
      }
      array->_values = values;
      }
    return array;
    }

  bool TJValueArray::is_array() const
  {
    return true;
  }

  bool TJValueArray::is_numeric(bool /*strict*/) const
  {
    return false;
  }

  unsigned int TJValueArray::get_number_of_items() const
  {
    if (_values == nullptr)
    {
      return 0;
    }
    if (TJNumberedValues::get_number_of_items() != -1)
    {
      return TJNumberedValues::get_number_of_items();
    }

    unsigned int count = 0;
#if TJ_INCLUDE_STDVECTOR == 1
    for (const auto& value : *_values)
    {
      if (!value->is_comment())
      {
        count++;
      }
    }
#else
    auto size = _values->size();
    for (unsigned int i = 0; i < size; ++i)
    {
      if (!_values->at(i)->is_comment())
      {
        count++;
      }
    }
#endif
    TJNumberedValues::set_number_of_items(count);
    return count;
  }

  unsigned int TJValueArray::get_number_of_elements() const
  {
    return _values == nullptr ? 0 : _values->size();
  }

  const TJValue& TJValueArray::operator [](int idx) const
  {
    const TJValue* val = at(idx);
    return val != nullptr ? *val : TJValue::null_value();
  }

  TJValue* TJValueArray::at(int idx) const
  {
    if (idx < 0)
    {
      return nullptr;
    }

    int current_idx = 0;
#if TJ_INCLUDE_STDVECTOR == 1
    if (_values == nullptr)
    {
      return nullptr;
    }
    for (auto* value : *_values)
    {
      if (!value->is_comment())
      {
        if (current_idx == idx)
        {
          return value;
        }
        current_idx++;
      }
    }
#else
    if (_values == nullptr)
    {
      return nullptr;
    }
    auto size = _values->size();
    for (unsigned int i = 0; i < size; ++i)
    {
      auto* value = _values->at(i);
      if (!value->is_comment())
      {
        if (current_idx == idx)
        {
          return value;
        }
        current_idx++;
      }
    }
#endif
    return nullptr;
  }

  TJValue* TJValueArray::element_at(int idx) const
  {
    if (idx < 0 || unsigned(idx) >= get_number_of_elements())
    {
      return nullptr;
    }
#if TJ_INCLUDE_STDVECTOR == 1
    return (*_values)[idx];
#else
    return _values->at(idx);
#endif
  }

  void TJValueArray::free_values()
  {
    if (_values == nullptr)
    {
      return;
    }

#if TJ_INCLUDE_STDVECTOR == 1
    for (auto var : *_values)
    {
      delete var;
    }
#endif
    delete _values;
    _values = nullptr;
  }

  /// <summary>
  /// Raise the error when a value in an array cannot be converted to a number.
  /// The offending value is added to the message as minified JSON, truncated if it is too long.
  /// Any character that is not printable ASCII is replaced with '?' so the message is always
  /// a safe char string, regardless of what TJCHAR is.
  /// </summary>
  /// <param name="parse_result"></param>
  /// <param name="value">The value that is not a number.</param>
  /// <param name="index">The index of the value in the array, (comments are not counted).</param>
  static void assign_array_value_not_a_number_and_throw(ParseResult& parse_result, const TJValue& value, const unsigned int index)
  {
    const unsigned int max_value_length = 32;
    const char* const ellipsis = "...";

    // the value, the ellipsis and the null terminator.
    char value_text[max_value_length + 4] = {};
    const TJCHAR* dumped_value = value.dump(formatting::minify);
    if (nullptr == dumped_value)
    {
      std::strcpy(value_text, "<unknown>");
    }
    else
    {
      unsigned int value_length = 0;
      while (dumped_value[value_length] != TJ_NULL_TERMINATOR && value_length < max_value_length)
      {
        const auto character = static_cast<unsigned long>(dumped_value[value_length]);
        if (character >= 0x20 && character <= 0x7E)
        {
          value_text[value_length] = static_cast<char>(character);
        }
        else
        {
          value_text[value_length] = '?';
        }
        ++value_length;
      }
      if (dumped_value[value_length] != TJ_NULL_TERMINATOR)
      {
        std::strcpy(value_text + value_length, ellipsis);
      }
    }

    char message[256] = {};
    std::snprintf(message, sizeof(message), "One or more values in the array is not a number! The value %s at index %u could not be converted to a number.", value_text, index);
    parse_result.assign_exception_message_and_throw(message);
  }

  std::vector<long double> TJValueArray::get_floats() const
  {
    const unsigned int count = get_number_of_items();
    std::vector<long double> values = {};
    values.reserve(count);
    const unsigned int elements_count = get_number_of_elements();
    unsigned int item_index = 0;
    for (unsigned int i = 0; i < elements_count; ++i)
    {
      auto* value = element_at(i);
      if (value->is_comment())
      {
        continue;
      }
      if (!value->is_number())
      {
        ParseResult _parse_result(_parse_options);
        assign_array_value_not_a_number_and_throw(_parse_result, *value, item_index);
        ++item_index;
        continue;
      }
      ++item_index;
      auto number = static_cast<TJValueNumber*>(value);
      values.push_back(number->get_float());
    }
    return values;
  }

  std::vector<long long> TJValueArray::get_numbers() const
  {
    const unsigned int count = get_number_of_items();
    std::vector<long long> values = {};
    values.reserve(count);
    const unsigned int elements_count = get_number_of_elements();
    unsigned int item_index = 0;
    for (unsigned int i = 0; i < elements_count; ++i)
    {
      auto* value = element_at(i);
      if (value->is_comment())
      {
        continue;
      }
      if (!value->is_number())
      {
        ParseResult _parse_result(_parse_options);
        assign_array_value_not_a_number_and_throw(_parse_result, *value, item_index);
        ++item_index;
        continue;
      }
      ++item_index;
      auto number = static_cast<TJValueNumber*>(value);
      values.push_back(number->get_number());
    }
    return values;
  }

  void TJValueArray::add_move(TJValue * value)
  {
    TJNumberedValues::reset_number_of_items();
    if (nullptr == value)
    {
      auto* nullObject = new TJValueNull(_parse_options);
      add_move(nullObject);
      return;
    }

    if (_values == nullptr)
    {
      _values = new TJLIST();
    }
#if TJ_INCLUDE_STDVECTOR == 1
    _values->push_back(value);
#else
    _values->add(value);
#endif
  }

  void TJValueArray::add(const TJValue * value)
  {
    if (nullptr == value)
    {
      auto* nullObject = new TJValueNull(_parse_options);
      add_move(nullObject);
      return;
    }
    add_move(value->clone());
  }

  void TJValueArray::add_raw_numbers(const std::vector<long long>&values)
  {
    for (const auto& value : values)
    {
      add_raw_number(value);
    }
  }

  void TJValueArray::add_raw_floats(const std::vector<long double>&values)
  {
    for (const auto& value : values)
    {
      add_raw_float(value);
    }
  }

  void TJValueArray::add_raw_number(long long value)
  {
    auto* objectNumber = new TJValueNumberInt(value, _parse_options);
    add_move(objectNumber);
  }

  void TJValueArray::add_raw_float(long double value)
  {
    auto* tjNumber = TJHelper::try_create_number_from_float(value, _parse_options);
    add_move(tjNumber);
  }

  void TJValueArray::add_boolean(bool value)
  {
    auto* objectBoolean = new TJValueBoolean(value, _parse_options);
    add_move(objectBoolean);
  }

  void TJValueArray::add_string(const char* value)
  {
    auto* objectString = new TJValueString(value, _parse_options);
    add_move(objectString);
  }

  void TJValueArray::remove_at(unsigned int index)
  {
    if (index >= get_number_of_items())
    {
      return;
    }

    unsigned int element_index = 0;
    unsigned int current_item_index = 0;
    auto size = _values->size();
    for (unsigned int i = 0; i < size; ++i)
    {
      if (!_values->at(i)->is_comment())
      {
        if (current_item_index == index)
        {
          element_index = i;
          break;
        }
        current_item_index++;
      }
    }

#if TJ_INCLUDE_STDVECTOR == 1
    delete (*_values)[element_index];
    _values->erase(_values->begin() + element_index);
#else
    _values->remove_at(element_index);
#endif
    TJNumberedValues::reset_number_of_items();
  }

  ///////////////////////////////////////
  /// TJValue Number
  TJValueNumber::TJValueNumber(const bool is_negative, const parse_options & options) :
    TJValue(options),
    _is_negative(is_negative)
  {
  }

  TJValueNumber::TJValueNumber(const TJValueNumber & other) :
    TJValue(other),
    _is_negative(other._is_negative)
  {
  }

  TJValueNumber::TJValueNumber(TJValueNumber && other) noexcept :
    TJValue(std::move(other)),
    _is_negative(other._is_negative)
  {
  }

  TJValueNumber& TJValueNumber::operator=(const TJValueNumber & other)
  {
    if (this != &other)
    {
      TJValue::operator=(other);
      _is_negative = other._is_negative;
    }
    return *this;
  }

  TJValueNumber& TJValueNumber::operator=(TJValueNumber && other) noexcept
  {
    if (this != &other)
    {
      TJValue::operator=(std::move(other));
      _is_negative = other._is_negative;
    }
    return *this;
  }

  bool TJValueNumber::is_number() const
  {
    return true;
  }

  bool TJValueNumber::is_numeric(bool /*strict*/) const
  {
    return true;
  }

  long double TJValueNumber::get_float() const
  {
    auto value_float = dynamic_cast<const TinyJSON::TJValueNumberFloat*>(this);
    if (nullptr != value_float)
    {
      return value_float->get_number();
    }

    auto value_int = dynamic_cast<const TinyJSON::TJValueNumberInt*>(this);
    if (nullptr != value_int)
    {
      return value_int->get_float();
    }

    auto value_exponent = dynamic_cast<const TinyJSON::TJValueNumberExponent*>(this);
    if (nullptr != value_exponent)
    {
      // probably over/underflow
      return static_cast<long double>(value_exponent->get_number());
    }

    ParseResult _parse_result(_parse_options);
    _parse_result.assign_exception_message_and_throw("The value is not a number!");
    return 0.0L;
  }

  /// <summary>
  /// Convert a long double to a long long, clamping the values that do not fit
  /// as casting them is undefined behaviour.
  /// </summary>
  /// <param name="value"></param>
  /// <returns></returns>
  static long long clamp_long_double_to_long_long(const long double value)
  {
    if (std::isnan(value))
    {
      return 0;
    }
    if (value >= static_cast<long double>(std::numeric_limits<long long>::max()))
    {
      return std::numeric_limits<long long>::max();
    }
    if (value <= static_cast<long double>(std::numeric_limits<long long>::min()))
    {
      return std::numeric_limits<long long>::min();
    }
    return static_cast<long long>(value);
  }

  long long TJValueNumber::get_number() const
  {
    auto value_float = dynamic_cast<const TinyJSON::TJValueNumberFloat*>(this);
    if (nullptr != value_float)
    {
      return clamp_long_double_to_long_long(value_float->get_number());
    }

    auto value_int = dynamic_cast<const TinyJSON::TJValueNumberInt*>(this);
    if (nullptr != value_int)
    {
      return value_int->get_number();
    }

    auto value_exponent = dynamic_cast<const TinyJSON::TJValueNumberExponent*>(this);
    if (nullptr != value_exponent)
    {
      // probably over/underflow
      return clamp_long_double_to_long_long(value_exponent->get_number());
    }

    ParseResult _parse_result(_parse_options);
    _parse_result.assign_exception_message_and_throw("The value is not a number!");
    return 0LL;
  }


  ///////////////////////////////////////
  /// TJValue whole Number
  TJValueNumberInt::TJValueNumberInt(const unsigned long long& number, const bool is_negative, const parse_options & options) :
    TJValueNumber(is_negative, options),
    _number(number)
  {
  }

  TJValueNumberInt::TJValueNumberInt(const long long& number, const parse_options & options) :
    TJValueNumber(number < 0, options),
    _number(number < 0 ? -1 * static_cast<unsigned long long>(number) : static_cast<unsigned long long>(number))
  {
  }

  TJValueNumberInt::TJValueNumberInt(const TJValueNumberInt & other) :
    TJValueNumber(other),
    _number(other._number)
  {
  }

  TJValueNumberInt::TJValueNumberInt(TJValueNumberInt && other) noexcept :
    TJValueNumber(std::move(other)),
    _number(other._number)
  {
  }

  TJValueNumberInt& TJValueNumberInt::operator=(const TJValueNumberInt & other)
  {
    if (this != &other)
    {
      TJValueNumber::operator=(other);
      _number = other._number;
    }
    return *this;
  }

  TJValueNumberInt& TJValueNumberInt::operator=(TJValueNumberInt && other) noexcept
  {
    if (this != &other)
    {
      TJValueNumber::operator=(std::move(other));
      _number = other._number;
    }
    return *this;
  }

  /// <summary>
  /// Allow each derived class to create a copy of itself.
  /// </summary>
  /// <returns></returns>
  TJValue* TJValueNumberInt::internal_clone() const
  {
    return new TJValueNumberInt(*this);
  }

  void TJValueNumberInt::internal_dump(internal_dump_configuration & configuration, const TJCHAR * current_indent) const
  {
    //  unused
    (void)current_indent;

    // if we have no fraction, then just return it.
    auto string = TJHelper::fast_number_to_string(_number, 0, _is_negative);

    // then the number
    if (!TJHelper::add_string_to_string(string, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
    {
      configuration._has_error = true;
    }

    delete[] string;
  }

  long long TJValueNumberInt::get_number() const
  {
    // the number is unsigned so it can be bigger than a long long, in that case we clamp it
    // rather than silently wrapping around
    const auto& max_long_long = static_cast<unsigned long long>(std::numeric_limits<long long>::max());
    if (_is_negative)
    {
      if (_number > max_long_long)
      {
        // this includes LLONG_MIN itself, (max+1), as we cannot do -1 * (max+1)
        return std::numeric_limits<long long>::min();
      }
      return -1 * static_cast<long long>(_number);
    }
    if (_number > max_long_long)
    {
      return std::numeric_limits<long long>::max();
    }
    return static_cast<long long>(_number);
  }

  long double TJValueNumberInt::get_float() const
  {
    // use the unsigned number directly so we do not lose the numbers that do not fit in a long long.
    const auto& number = static_cast<long double>(_number);
    return _is_negative ? -1 * number : number;
  }

  ///////////////////////////////////////
  /// TJValue float Number
  TJValueNumberFloat::TJValueNumberFloat(const unsigned long long& number, const unsigned long long& fraction, const unsigned int fraction_exponent, bool is_negative, const parse_options & options) :
    TJValueNumber(is_negative, options),
    _string(nullptr),
    _number(number),
    _fraction(fraction),
    _fraction_exponent(fraction_exponent)
  {
  }

  TJValueNumberFloat::TJValueNumberFloat(long double number, const parse_options & options) :
    TJValueNumber(number < 0.0L, options),
    _string(nullptr),
    _number(0),
    _fraction(0),
    _fraction_exponent(0)
  {
    if (std::isnan(number) || std::isinf(number))
    {
      _fraction_exponent = 0xFFFFFFFF;
      if (std::isnan(number))
      {
        _number = 1;
      }
      else
      {
        _number = 2;
      }
    }
    else
    {
      TJHelper::split_float(number, _number, _fraction, _fraction_exponent);
    }
  }

  TJValueNumberFloat::TJValueNumberFloat(const TJValueNumberFloat & other) :
    TJValueNumber(other),
    _string(nullptr),
    _number(other._number),
    _fraction(other._fraction),
    _fraction_exponent(other._fraction_exponent)
  {
    if (other._string != nullptr)
    {
      const auto& length = TJHelper::string_length(other._string);
      _string = new TJCHAR[length + 1];
      TJHelper::copy_string(other._string, _string, length);
    }
  }

  TJValueNumberFloat::TJValueNumberFloat(TJValueNumberFloat && other) noexcept :
    TJValueNumber(std::move(other)),
    _string(other._string),
    _number(other._number),
    _fraction(other._fraction),
    _fraction_exponent(other._fraction_exponent)
  {
    other._string = nullptr;
  }

  TJValueNumberFloat& TJValueNumberFloat::operator=(const TJValueNumberFloat & other)
  {
    if (this != &other)
    {
      TJValueNumber::operator=(other);
      if (_string != nullptr)
      {
        delete[] _string;
        _string = nullptr;
      }
      _number = other._number;
      _fraction = other._fraction;
      _fraction_exponent = other._fraction_exponent;
      if (other._string != nullptr)
      {
        const auto& length = TJHelper::string_length(other._string);
        _string = new TJCHAR[length + 1];
        TJHelper::copy_string(other._string, _string, length);
      }
    }
    return *this;
  }

  TJValueNumberFloat& TJValueNumberFloat::operator=(TJValueNumberFloat && other) noexcept
  {
    if (this != &other)
    {
      TJValueNumber::operator=(std::move(other));
      if (_string != nullptr)
      {
        delete[] _string;
      }
      _string = other._string;
      _number = other._number;
      _fraction = other._fraction;
      _fraction_exponent = other._fraction_exponent;
      other._string = nullptr;
    }
    return *this;
  }

  TJValueNumberFloat::~TJValueNumberFloat()
  {
    if (nullptr != _string)
    {
      delete[] _string;
    }
  }

  void TJValueNumberFloat::make_string_if_needed() const
  {
    if (nullptr != _string)
    {
      return;
    }

    if (_fraction_exponent == 0xFFFFFFFF)
    {
      if (_number == 1)
      {
        _string = new TJCHAR[4];
        TJHelper::copy_string(TJCHARPREFIX("NaN"), _string, 3);
      }
      else
      {
        if (_is_negative)
        {
          _string = new TJCHAR[10];
          TJHelper::copy_string(TJCHARPREFIX("-Infinity"), _string, 9);
        }
        else
        {
          _string = new TJCHAR[9];
          TJHelper::copy_string(TJCHARPREFIX("Infinity"), _string, 8);
        }
      }
      return;
    }

    _string = TJHelper::fast_number_and_fraction_to_string(_number, _fraction, _fraction_exponent, _is_negative);
  }

  /// <summary>
  /// Allow each derived class to create a copy of itself.
  /// </summary>
  /// <returns></returns>
  TJValue* TJValueNumberFloat::internal_clone() const
  {
    return new TJValueNumberFloat(*this);
  }

  void TJValueNumberFloat::internal_dump(internal_dump_configuration & configuration, const TJCHAR * current_indent) const
  {
    // unused
    (void)current_indent;

    // make sthe string is needed
    make_string_if_needed();
    if (nullptr == _string)
    {
      configuration._has_error = true;
      return;
    }

    // then the number
    if (!TJHelper::add_string_to_string(_string, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
    {
      configuration._has_error = true;
    }
  }

  long double TJValueNumberFloat::get_number() const
  {
    if (_fraction_exponent == 0xFFFFFFFF)
    {
      if (_number == 1)
      {
        return std::numeric_limits<long double>::quiet_NaN();
      }
      return (_is_negative ? -1.0L : 1.0L) * std::numeric_limits<long double>::infinity();
    }

    if (_fraction == 0) {
      return static_cast<long double>(_number);
    }

    if (_fraction_exponent > static_cast<unsigned int>(TJ_MAX_NUMBER_OF_DIGGITS))
    {
      // the fraction has a lot of leading zeros, 10^_fraction_exponent does not fit in an unsigned long long
      const auto& fraction = static_cast<long double>(_fraction) / std::pow(10.0L, static_cast<long double>(_fraction_exponent));
      return (_is_negative ? -1 : 1) * (static_cast<long double>(_number) + fraction);
    }

    // Convert b to its fractional form
    auto pow = static_cast<long double>(TJHelper::fast_power_of_10(_fraction_exponent));
    const auto& whole_number = _number * pow + _fraction;

    // Combine the number and the fraction
    return (_is_negative ? -1 : 1) * (whole_number / pow);
  }

  ///////////////////////////////////////
  /// TJValue float Number
  TJValueNumberExponent::TJValueNumberExponent(const unsigned long long& number, const unsigned long long& fraction, const unsigned int fraction_exponent, const int exponent, bool is_negative, const parse_options & options) :
    TJValueNumber(is_negative, options),
    _string(nullptr),
    _number(number),
    _fraction(fraction),
    _fraction_exponent(fraction_exponent),
    _exponent(exponent)
  {
  }

  TJValueNumberExponent::TJValueNumberExponent(const TJValueNumberExponent & other) :
    TJValueNumber(other),
    _string(nullptr),
    _number(other._number),
    _fraction(other._fraction),
    _fraction_exponent(other._fraction_exponent),
    _exponent(other._exponent)
  {
    if (other._string != nullptr)
    {
      const auto& length = TJHelper::string_length(other._string);
      _string = new TJCHAR[length + 1];
      TJHelper::copy_string(other._string, _string, length);
    }
  }

  TJValueNumberExponent::TJValueNumberExponent(TJValueNumberExponent && other) noexcept :
    TJValueNumber(std::move(other)),
    _string(other._string),
    _number(other._number),
    _fraction(other._fraction),
    _fraction_exponent(other._fraction_exponent),
    _exponent(other._exponent)
  {
    other._string = nullptr;
  }

  TJValueNumberExponent& TJValueNumberExponent::operator=(const TJValueNumberExponent & other)
  {
    if (this != &other)
    {
      TJValueNumber::operator=(other);
      if (_string != nullptr)
      {
        delete[] _string;
        _string = nullptr;
      }
      _number = other._number;
      _fraction = other._fraction;
      _fraction_exponent = other._fraction_exponent;
      _exponent = other._exponent;
      if (other._string != nullptr)
      {
        const auto& length = TJHelper::string_length(other._string);
        _string = new TJCHAR[length + 1];
        TJHelper::copy_string(other._string, _string, length);
      }
    }
    return *this;
  }

  TJValueNumberExponent& TJValueNumberExponent::operator=(TJValueNumberExponent && other) noexcept
  {
    if (this != &other)
    {
      TJValueNumber::operator=(std::move(other));
      if (_string != nullptr)
      {
        delete[] _string;
      }
      _string = other._string;
      _number = other._number;
      _fraction = other._fraction;
      _fraction_exponent = other._fraction_exponent;
      _exponent = other._exponent;
      other._string = nullptr;
    }
    return *this;
  }

  TJValueNumberExponent::~TJValueNumberExponent()
  {
    if (_string != nullptr)
    {
      delete[] _string;
    }
  }

  long double TJValueNumberExponent::get_number() const
  {
    // Convert the fractional part to a long double, properly scaled
    long double fractional = static_cast<long double>(_fraction);
    fractional /= std::pow(10.0L, _fraction_exponent);

    // Combine whole and fraction
    long double value = static_cast<long double>(_number) + fractional;
    if (_is_negative)
    {
      value *= -1.0L;
    }

    // Apply the exponent
    value *= std::pow(10.0L, _exponent);

    // Optional: check for overflow/underflow
    if (value > std::numeric_limits<long double>::max())
    {
      return std::numeric_limits<long double>::infinity();
    }
    if (value != 0.0L && std::abs(value) < std::numeric_limits<long double>::min())
    {
      return 0.0L;
    }
    return value;
  }

  /// <summary>
  /// Allow each derived class to create a copy of itself.
  /// </summary>
  /// <returns></returns>
  TJValue* TJValueNumberExponent::internal_clone() const
  {
    return new TJValueNumberExponent(*this);
  }

  void TJValueNumberExponent::internal_dump(internal_dump_configuration & configuration, const TJCHAR * current_indent) const
  {
    // unused
    (void)current_indent;

    // we only create the string value when the caller asks for it.
    // this is to make sure that we do not create it on parsing.
    make_string_if_needed();
    if (nullptr == _string)
    {
      configuration._has_error = true;
      return;
    }

    // then the number
    if (!TJHelper::add_string_to_string(_string, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
    {
      configuration._has_error = true;
    }
  }

  void TJValueNumberExponent::make_string_if_needed() const
  {
    if (nullptr != _string)
    {
      return;
    }
    _string = TJHelper::fast_number_fraction_and_exponent_to_string(_number, _fraction, _fraction_exponent, _exponent, _is_negative);
  }

  ///////////////////////////////////////
  /// TJValueComment
  TJValueComment::TJValueComment(const TJCHAR* value, const parse_options& options) :
    TJValue(options),
    _value(nullptr)
  {
    if (value != nullptr)
    {
      const auto& length = TJHelper::string_length(value);
      _value = new TJCHAR[length + 1];
      TJHelper::copy_string(value, _value, length);
    }
  }

  TJValueComment::TJValueComment(const TJValueComment& other) :
    TJValue(other),
    _value(nullptr)
  {
    if (other._value != nullptr)
    {
      const auto& length = TJHelper::string_length(other._value);
      _value = new TJCHAR[length + 1];
      TJHelper::copy_string(other._value, _value, length);
    }
  }

  TJValueComment::TJValueComment(TJValueComment&& other) noexcept :
    TJValue(std::move(other)),
    _value(other._value)
  {
    other._value = nullptr;
  }

  TJValueComment& TJValueComment::operator=(const TJValueComment& other)
  {
    if (this != &other)
    {
      TJValue::operator=(other);
      free_value();
      if (other._value != nullptr)
      {
        const auto& length = TJHelper::string_length(other._value);
        _value = new TJCHAR[length + 1];
        TJHelper::copy_string(other._value, _value, length);
      }
    }
    return *this;
  }

  TJValueComment& TJValueComment::operator=(TJValueComment&& other) noexcept
  {
    if (this != &other)
    {
      TJValue::operator=(std::move(other));
      free_value();
      _value = other._value;
      other._value = nullptr;
    }
    return *this;
  }

  TJValueComment::~TJValueComment()
  {
    free_value();
  }

  bool TJValueComment::is_comment() const
  {
    return true;
  }

  bool TJValueComment::is_numeric(bool /*strict*/) const
  {
    return false;
  }

  const TJCHAR* TJValueComment::raw_value() const
  {
    return _value == nullptr ? TJCHARPREFIX("") : _value;
  }

  TJValue* TJValueComment::internal_clone() const
  {
    return new TJValueComment(*this);
  }

  TJValueComment* TJValueComment::move(TJCHAR*& value, const parse_options& options)
  {
    auto comment = new TJValueComment(nullptr, options);
    comment->_value = value;
    value = nullptr;
    return comment;
  }

  void TJValueComment::internal_dump(internal_dump_configuration& configuration, const TJCHAR* current_indent) const
  {
    // If we are minifying, we don't want comments.
    if (configuration._formatting == formatting::minify)
    {
      return;
    }

    (void)current_indent;
    if (_value != nullptr)
    {
      if (!TJHelper::add_string_to_string(_value, configuration._buffer, configuration._buffer_pos, configuration._buffer_max_length))
      {
        configuration._has_error = true;
      }
    }
  }

  void TJValueComment::free_value()
  {
    if (nullptr != _value)
    {
      delete[] _value;
    }
    _value = nullptr;
  }
} // TinyJSON

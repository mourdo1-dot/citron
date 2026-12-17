require 'base64'
require 'json'
require 'securerandom'
require_relative 'sampling'

module Citron
  # Text turns, images and function calls in the Qwen4 GGUF chat template.
  class Chat
    IMAGE = '<|vision_start|><|image_pad|><|vision_end|>'

    # Message text is marked in the rendered prompt with bytes that valid UTF-8
    # never contains, so that the tokens of its text are never read as the
    # template's delimiters (see Chat.tokens).
    OPEN = "\xFF".b.freeze
    CLOSE = "\xFE".b.freeze
    attr_reader :tools

    # The bytes of each image in the last prompt, in order of appearance.
    attr_reader :images

    def initialize(messages, tools, choice)
      raise ArgumentError, 'messages must be a nonempty array' unless messages.is_a?(Array) && !messages.empty?
      # After imranZMiko a3054ca: clients send "required", a named function or nothing; all are served as auto.
      choice = 'auto' if choice.nil? || choice == 'required' || (choice.is_a?(Hash) && choice['type'] == 'function')
      raise ArgumentError, 'tool_choice must be auto or none' unless %w[auto none].include?(choice)
      tools ||= []
      raise ArgumentError, 'tools must be an array' unless tools.is_a?(Array)
      @messages = messages
      @images = []
      @tools = choice == 'none' ? [] : tools
      @schemas = @tools.to_h do |tool|
        f = tool['function'] if tool.is_a?(Hash) && tool['type'] == 'function'
        raise ArgumentError, 'expected a function tool definition' unless f.is_a?(Hash) && identifier?(f['name'])
        params = f['parameters'] || {}
        raise ArgumentError, 'expected function parameters schema' unless params.is_a?(Hash) && (params['properties'].nil? || params['properties'].is_a?(Hash))
        [f['name'], params['properties'] || {}]
      end
    end

    def prompt(sampling)
      header = "<|im_start|>system\nReasoning effort is set to #{Sampling::DEFAULT_EFFORT}."
      unless @tools.empty?
        header << "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        header << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        @tools.each { |tool| header << "#{plain(JSON.generate(tool))}\n" }
        header << "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        header << "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
      end
      @images = []
      turns = @messages.map do |msg|
        raise ArgumentError, 'invalid chat message' unless msg.is_a?(Hash) && %w[system developer user assistant tool].include?(msg['role'])
        role = msg['role'] == 'developer' ? 'system' : msg['role']
        content = msg['content']
        if content.is_a?(Array)
          content = content.map do |part|
            raise ArgumentError, 'expected a content part object' unless part.is_a?(Hash)
            case part['type']
            when 'text'
              plain(part['text'])
            when 'image_url', 'image'
              raise ArgumentError, 'system and tool messages cannot contain images' unless %w[user assistant].include?(role)
              @images << image_bytes(part['image_url'] || part['image'] || part)
              IMAGE
            else
              raise ArgumentError, "unsupported content part #{part['type'].inspect}"
            end
          end.join
        end
        content = '' if content.nil?
        unless msg['content'].is_a?(Array)
          checked(content)
          content = plain(role == 'assistant' ? content.strip : content)
        end
        if role == 'assistant'
          content = "<think>#{plain(checked(msg['reasoning_content'] || msg['reasoning'] || '').strip)}</think>#{content}"
          calls = msg['tool_calls'] || []
          raise ArgumentError, 'tool_calls must be an array' unless calls.is_a?(Array)
          calls.each { |call| content << render_call(call) }
        elsif role == 'tool'
          content += "\n"
        end
        "<|im_start|>#{role}\n#{content}<|im_end|>\n"
      end
      sampling.format_prompt(header + "<|im_end|>\n" + turns.join)
    end

    # Tolerant like PolyStrata's tool parser: a missing </function> or final </parameter>, a "functions." prefix
    # or other capitals in the name, and calls written as JSON ({"name": ..., "arguments": {...}}) still run.
    # 2026-12-15 a local project: two edits written inside one <tool_call> block, the second opened with
    # "<function>\n<parameter=edit>" instead of "<function=edit>". The whole block failed to parse and both edits were lost.
    # A block holding several <function=...> calls (or a <parameter=TOOL> that names a tool right after a
    # </function>) is split into one call each; each part must still parse on its own.
    def parse_calls(text)
      one = parse_call(text)
      return [one] if one
      body = text.to_s.strip
      return nil unless body.scan('</function>').size >= 1
      pieces = body.split(%r{</function>\s*}).map(&:strip).reject(&:empty?)
      return nil if pieces.size < 2
      calls = pieces.map do |piece|
        piece = piece.sub(/\A(?:<function>\s*)?<parameter=([^>\n]+)>/) { |m| tool_name(Regexp.last_match(1)) ? "<function=#{Regexp.last_match(1)}>" : m }
        parse_call("#{piece}\n</function>")
      end
      calls.all? ? calls : nil
    end

    # The tokens of a prompt rendered by #prompt. As llama.cpp does, the text of
    # special tokens (SPECIALS, from Vocab.specials) is matched first, longest
    # first, and the text between them is tokenized as ordinary text. Within
    # message text only user-defined tokens are matched, as llama.cpp does when
    # not parsing special tokens, so that a message can mention <|im_end|>
    # without ending itself. Without such mentions, the tokens are those of the
    # unmarked prompt tokenized whole.
    # Per-server cache of exact, already delimited tokenizer inputs. It never
    # changes where ordinary text is split or which special tokens are accepted.
    class TokenFragments
      MAX_BYTES = 16 * 1024 * 1024
      MAX_ENTRIES = 4096
      MAX_FRAGMENT = 2 * 1024 * 1024

      def initialize(vocab)
        @vocab = vocab
        @entries = {}
        @bytes = 0
        @lock = Mutex.new
      end

      def tokens(text)
        return Vocab.tokens(@vocab, text, false, false) if text.bytesize > MAX_FRAGMENT
        @lock.synchronize do
          if (entry = @entries.delete(text))
            @entries[entry[0]] = entry
            return entry[1]
          end
        end
        ids = Vocab.tokens(@vocab, text, false, false)
        size = text.bytesize + ids.size * 8 + 160
        return ids if size > MAX_BYTES
        @lock.synchronize do
          if (entry = @entries.delete(text))
            @entries[entry[0]] = entry
            return entry[1]
          end
          while @entries.length >= MAX_ENTRIES || @bytes + size > MAX_BYTES
            _, evicted = @entries.shift
            @bytes -= evicted.last
          end
          key = (String.new(capacity: text.bytesize, encoding: text.encoding) << text).freeze
          @entries[key] = [key, ids.freeze, size]
          @bytes += size
        end
        ids
      end
    end

    def self.tokens(vocab, specials, marked, fragments = nil)
      text = +''.b
      spans = []
      position = 0
      while (open = marked.index(OPEN, position))
        close = marked.index(CLOSE, open + 1) or raise ArgumentError, 'unterminated message text'
        text << marked.byteslice(position, open - position)
        spans << [text.bytesize, text.bytesize + close - open - 1]
        text << marked.byteslice(open + 1, close - open - 1)
        position = close + 1
      end
      text << marked.byteslice(position, marked.bytesize - position)
      inside = ->(from, to) do
        i = spans.bsearch_index { |_, finish| finish > from }
        i && spans[i][0] < to
      end
      pieces = [[0, text.bytesize]]
      specials.each do |id, special, user_defined|
        needle = special.b
        next if needle.empty? || !text.include?(needle)
        pieces = pieces.flat_map do |piece|
          next [piece] if piece.is_a?(Integer)
          from, to = piece
          out = []
          search = from
          while (match = text.index(needle, search)) && match + needle.bytesize <= to
            unless user_defined || !inside.(match, match + needle.bytesize)
              search = match + 1
              next
            end
            out << [from, match] if match > from
            out << id
            from = search = match + needle.bytesize
          end
          out << [from, to] if to > from
          out
        end
      end
      ids = Vocab.tokens(vocab, 'a', true, true)
      bare = Vocab.tokens(vocab, 'a', false, false)
      cut = ids.each_cons(bare.size).find_index(bare) || 0
      head, tail = ids.first(cut), ids.drop(cut + bare.size)
      head + pieces.flat_map do |piece|
        next [piece] if piece.is_a?(Integer)
        fragment = text.byteslice(piece[0], piece[1] - piece[0]).force_encoding(Encoding::UTF_8)
        fragments ? fragments.tokens(fragment) : Vocab.tokens(vocab, fragment, false, false)
      end + tail
    end

    def parse_call(text)
      body = text.strip
      return parse_json_call(body) if body.start_with?('{')
      # 2026-12-14 Diablo chat: "<tool_call>\n=shell: node ...\n<function=shell>..." - a short slip before the
      # real <function=...> block made the whole call text. Up to 200 characters of stray text before it are skipped.
      if !body.start_with?('<function=') && (at = body.index('<function=')) && at <= 200
        body = body[at..]
      end
      match = /\A<function=([^>\n]+)>\s*(.*?)\s*(?:<\/function>\s*)?\z/m.match(body)
      return unless match && (name = tool_name(match[1])) && (properties = @schemas[name])
      args = {}
      rest = match[2]
      until rest.empty?
        param = /\A<parameter=([^>\n]+)>\n?(.*?)\n?(?:<\/parameter>\s*|\z)/m.match(rest)
        return unless param
        key, val = param.captures
        args[key.strip] = typed(properties[key.strip], val)
        rest = param.post_match
      end
      call(name, args)
    end

    private

    def call(name, args) = {id: "call_#{SecureRandom.hex(10)}", type: 'function', function: {name: name, arguments: JSON.generate(args)}}

    def typed(schema, val)
      return val unless schema.is_a?(Hash) && schema['type'] && schema['type'] != 'string'
      JSON.parse(val)
    rescue JSON::ParserError
      val # some schemas allow either strings or other JSON values
    end

    def tool_name(raw)
      name = raw.strip
      return name if @schemas.key?(name)
      bare = name.sub(/\A(?:functions?|tools?|default_api)[.:]/i, '')
      @schemas.keys.find { |k| k == bare } || @schemas.keys.find { |k| k.casecmp?(bare) }
    end

    def parse_json_call(body)
      obj = JSON.parse(body)
      return unless obj.is_a?(Hash) && obj['name'].is_a?(String) && (name = tool_name(obj['name']))
      args = obj['arguments'] || obj['parameters'] || {}
      args = JSON.parse(args) if args.is_a?(String)
      args.is_a?(Hash) ? call(name, args) : nil
    rescue JSON::ParserError
      nil
    end

    def identifier?(s) = s.is_a?(String) && !s.empty? && !s.match?(/[<>\r\n]/)

    def checked(text)
      raise ArgumentError, 'expected text message content' unless text.is_a?(String)
      text
    end

    # Text from a message, marked for Chat.tokens.
    def plain(text)
      text = checked(text).dup.force_encoding(Encoding::UTF_8)
      text = text.scrub unless text.valid_encoding?
      text.empty? ? text.b : OPEN + text.b + CLOSE
    end

    # Images arrive inline as data URLs: the server fetches nothing.
    def image_bytes(image)
      url = image.is_a?(Hash) ? image['url'] : image
      match = %r{\Adata:image/[\w.+-]+;base64,(.*)\z}m.match(url.to_s)
      return Base64.decode64(match[1]) if match
      # A local file path (some clients send one for a screenshot they just took).
      path = url.to_s.delete_prefix('file://')
      return File.binread(path) if !path.empty? && File.file?(path)
      raise ArgumentError, 'expected an image as a base64 data URL'
    end

    def render_call(call)
      f = call['function'] if call.is_a?(Hash) && call['type'] == 'function'
      raise ArgumentError, 'invalid assistant tool call' unless f.is_a?(Hash) && identifier?(f['name'])
      args = f['arguments']
      args = JSON.parse(args) if args.is_a?(String)
      raise ArgumentError, 'function arguments must be a JSON object' unless args.is_a?(Hash)
      result = "<tool_call>\n<function=#{plain(f['name'])}>\n"
      args.each do |key,value|
        raise ArgumentError, 'invalid parameter name' unless identifier?(key)
        result << "<parameter=#{plain(key)}>\n#{plain(checked(value.is_a?(String) ? value : JSON.generate(value)))}\n</parameter>\n"
      end
      result + "</function>\n</tool_call>"
    end
  end
end
